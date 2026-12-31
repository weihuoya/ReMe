#!/usr/bin/env python3
"""UserPromptSubmit recall hook for ReMe 0.5 `reme5` (calls /jobs/recall over HTTP)."""

import json
import os
import re
import sys
import time
import urllib.request

_CANDIDATES = os.environ.get("REME_URLS", "http://127.0.0.1:2333,http://192.168.10.155:2333").split(",")
_TRIVIAL = {
    "继续",
    "好",
    "好的",
    "可以",
    "是的",
    "对",
    "嗯",
    "ok",
    "okay",
    "go",
    "yes",
    "no",
    "continue",
    "yes please",
    "do it",
}
_HEADER = (
    "The following are clues recalled from ReMe history "
    "(may be outdated; rely on the current repository and actual test results):"
)
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_MIN_SCORE = float(os.environ.get("REME_RECALL_HOOK_MIN_SCORE", "0.55") or 0.55)
_GLOBAL_MIN_SCORE = float(os.environ.get("REME_RECALL_HOOK_GLOBAL_MIN_SCORE", "0.65") or 0.65)
_CROSS_MIN_SCORE = float(os.environ.get("REME_RECALL_HOOK_CROSS_MIN_SCORE", "0.70") or 0.70)
_MAX_ITEMS = 2
_SESSION_FETCH_LIMIT = 20
_GLOBAL_FETCH_LIMIT = 20
_QUERY_CHARS = 800
_SUMMARY_CHARS = 200
_RRF_K = 60
_KEYWORD_MIN_RATIO = 0.5
_WORKSPACE = os.environ.get("REME_WORKSPACE", "/storage/games-external/opt/reme5/workspace")
_REPO_CACHE_PATH = os.environ.get(
    "REME_RECALL_HOOK_REPO_CACHE",
    os.path.join(os.path.expanduser("~"), ".cache", "reme-recall", "session-repos.json"),
)
_REPO_CACHE_TTL = 300.0
_REPO_ROOT_CACHE: dict[str, str] = {}
_LEXICAL_RE = re.compile(
    r"(?:"
    r"(?:^|[^\w])/[^\s]+"
    r"|\bremefs://\S+"
    r"|\b[vV]?\d+\.\d+(?:\.\d+)*\b"
    r"|(?:\berror\b|\bHTTP\b|\bERR\b|错误(?:码)?)[-_ #:]?\d{2,}\b"
    r"|\b[a-z][a-z0-9]*_[a-z0-9_]+\b"
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"
    r"|\b[A-Z][A-Z0-9_]{2,}\b"
    r"|\b[a-z][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)+\b"
    r")"
)


def _read_token() -> str:
    tok = os.environ.get("REME_MCP_TOKEN", "").strip()
    if tok:
        return tok
    path = os.path.join(os.path.expanduser("~"), ".kimi-code", "reme-mcp.token")
    try:
        with open(path, encoding="utf-8") as f:
            tok = f.read().strip()
        if tok:
            return tok
    except OSError:
        pass
    try:
        with open("/storage/games-external/opt/reme5/start.sh", encoding="utf-8") as f:
            m = re.search(r'REME_MCP_TOKEN="\$\{REME_MCP_TOKEN:-([0-9a-f]+)\}"', f.read())
        return m.group(1) if m else ""
    except OSError:
        return ""


_TOKEN = _read_token()


def _post(base: str, path: str, body: dict, timeout: float) -> dict | None:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if _TOKEN:
        headers["Authorization"] = "Bearer " + _TOKEN
    req = urllib.request.Request(
        base.rstrip("/") + path, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        # Direct HTTP for local/LAN service: never route ReMe requests through shell HTTP_PROXY env.
        with _OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None


def _prompt_text(payload: dict) -> str:
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return prompt.strip()
    if isinstance(prompt, list):
        parts = []
        for part in prompt:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text" and (part.get("text") or "").strip():
                parts.append(part["text"].strip())
        return "\n".join(parts).strip()
    for key in ("matcher", "user_prompt", "prompt_text"):
        value = payload.get(key)
        if isinstance(value, str):
            return value.strip()
    return ""


def _strip_frontmatter(text: str) -> str:
    lines = text.lstrip("\ufeff").splitlines()
    while True:
        start = next((i for i, line in enumerate(lines) if line.strip()), None)
        if start is None or lines[start].strip() != "---":
            break
        end = next((i for i in range(start + 1, len(lines)) if lines[i].strip() == "---"), None)
        if end is None:
            break
        lines = lines[end + 1 :]
    return "\n".join(lines)


def _summary(text: str, limit: int = 110) -> str:
    text = _strip_frontmatter(text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and ln.strip() != "---"]
    body = " ".join(lines)
    body = re.sub(r"description:\s*'?", "", body, count=1)
    body = re.sub(r"\s+", " ", body).strip("'\" ")
    return body[:limit] + ("..." if len(body) > limit else "")


def _query_text(text: str) -> str:
    if len(text) <= _QUERY_CHARS:
        return text
    return text[:549] + "\n" + text[-250:]


def _is_lexical_query(text: str) -> bool:
    return bool(_LEXICAL_RE.search(text))


def _session_key(path: str) -> str:
    parts = path.replace("remefs://", "").split("/")
    return "/".join(parts[:3]) if len(parts) >= 3 and parts[0] == "session" else path


def _read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _repo_root(path: str) -> str:
    if not path or not isinstance(path, str):
        return ""
    start = os.path.realpath(path)
    if start in _REPO_ROOT_CACHE:
        return _REPO_ROOT_CACHE[start]
    cur = start
    root = ""
    while True:
        if os.path.exists(os.path.join(cur, ".git")):
            root = cur
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    root = root or start
    _REPO_ROOT_CACHE[start] = root
    return root


def _session_index_workdirs(sessions_root: str) -> dict[str, str]:
    index_path = os.path.join(os.path.dirname(sessions_root.rstrip("/")), "session_index.jsonl")
    workdirs: dict[str, str] = {}
    try:
        with open(index_path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if (
                    isinstance(row, dict)
                    and isinstance(row.get("sessionId"), str)
                    and isinstance(row.get("workDir"), str)
                ):
                    workdirs[row["sessionId"]] = row["workDir"]
    except OSError:
        pass
    return workdirs


def _session_dirs(workspace: str) -> list[tuple[str, str, str]]:
    found = []
    base = os.path.join(workspace, "session")
    try:
        harnesses = sorted(os.listdir(base))
    except OSError:
        return found
    for harness in harnesses:
        hdir = os.path.join(base, harness)
        if not os.path.isdir(hdir):
            continue
        try:
            sids = sorted(os.listdir(hdir))
        except OSError:
            continue
        for sid in sids:
            if os.path.isdir(os.path.join(hdir, sid)):
                found.append((f"session/{harness}/{sid}", harness, sid))
    return found


def _session_repo_map(workspace: str, session_dirs: list[tuple[str, str, str]]) -> dict[str, str]:
    stamps = {}
    for sub in [""] + sorted({h for _, h, _ in session_dirs}):
        path = os.path.join(workspace, "session", sub)
        try:
            stamps[sub] = os.stat(path).st_mtime_ns
        except OSError:
            stamps[sub] = -1
    cached = _read_json(_REPO_CACHE_PATH)
    if (
        cached.get("v") == 1
        and cached.get("stamps") == stamps
        and isinstance(cached.get("map"), dict)
        and time.time() - float(cached.get("ts") or 0) < _REPO_CACHE_TTL
    ):
        return {k: v for k, v in cached["map"].items() if isinstance(k, str) and isinstance(v, str)}

    workdirs = None
    repo_map: dict[str, str] = {}
    repo_roots: dict[str, str] = {}
    for rel_dir, harness, sid in session_dirs:
        meta = _read_json(os.path.join(workspace, "resource", harness, sid, "meta.json"))
        rel_path = meta.get("path") if isinstance(meta.get("path"), str) else ""
        root = meta.get("root") if isinstance(meta.get("root"), str) else ""
        parts = rel_path.replace("\\", "/").strip("/").split("/") if rel_path else []
        cwd = ""
        if root and len(parts) >= 3:
            state = _read_json(os.path.join(root, parts[0], parts[1], "state.json"))
            if isinstance(state.get("cwd"), str):
                cwd = state["cwd"].strip()
            if not cwd or workdirs is None:
                if workdirs is None:
                    workdirs = _session_index_workdirs(root)
                cwd = cwd or workdirs.get(parts[1], "")
        if not cwd:
            if workdirs is None:
                workdirs = _session_index_workdirs(
                    os.environ.get("REME_KIMI_SESSIONS", os.path.expanduser("~/.kimi-code/sessions"))
                )
            cwd = workdirs.get(sid, "")
        if cwd:
            if cwd not in repo_roots:
                repo_roots[cwd] = _repo_root(cwd)
            repo_map[rel_dir] = repo_roots[cwd]

    payload = {"v": 1, "ts": time.time(), "stamps": stamps, "map": repo_map}
    try:
        os.makedirs(os.path.dirname(_REPO_CACHE_PATH), exist_ok=True)
        tmp = f"{_REPO_CACHE_PATH}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, _REPO_CACHE_PATH)
    except OSError:
        pass
    return repo_map


_PATH_RE = re.compile(r"(?<![:/])/(?:[^\s/<>\"'()\[\]（）【】，。；、：,;:]+/?)+")


def _existing_path_prefix(token: str) -> str:
    cur = token.rstrip("/")
    for _ in range(80):
        if len(cur) < 6 or not cur.startswith("/"):
            return ""
        if os.path.exists(cur):
            return cur
        cur = cur[:-1].rstrip()
    return ""


def _prompt_repo_roots(prompt: str, repo_names: dict[str, str]) -> set[str]:
    repos = set()
    for match in _PATH_RE.finditer(prompt or ""):
        path = _existing_path_prefix(match.group(0))
        if path:
            root = _repo_root(path)
            if root:
                repos.add(root)
    for name, root in repo_names.items():
        if len(name) < 3:
            continue
        body = r"[-_ ]".join(re.escape(part) for part in re.split(r"[-_]", name) if part)
        pattern = r"(?<![A-Za-z0-9_])" + body + r"(?![A-Za-z0-9_])"
        if re.search(pattern, prompt or "", re.IGNORECASE):
            repos.add(root)
    return repos


_TAGS_BLOCK_RE = re.compile(r"memory_tags:\s*\n((?:[ \t]*-[ \t]*[^\n]+\n?)+)")
_TAGS_INLINE_RE = re.compile(r"memory_tags:\s*\[([^\]]*)\]")
_DATE_STEM_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_REPO_LINE_RE = re.compile(r"(?:\bRepo|仓库)\s*[:：]\s*`?(/[^\s`\n]+)")


def _global_repo_roots(item: dict, repo_names: dict[str, str]) -> set[str]:
    path = str(item.get("path", "")).replace("remefs://", "")
    snippet = str(item.get("snippet") or "")
    roots: set[str] = set()
    block = _TAGS_BLOCK_RE.search(snippet)
    tags = [line.strip().lstrip("-").strip() for line in block.group(1).splitlines()] if block else []
    inline = _TAGS_INLINE_RE.search(snippet)
    if inline:
        tags.extend(inline.group(1).split(","))
    for raw in tags:
        tag = raw.strip().strip("'\"").lower()
        if tag in repo_names:
            roots.add(repo_names[tag])
    if roots:
        return roots
    stem = os.path.basename(path).lower()
    if stem.endswith(".md"):
        stem = stem[:-3]
    for name in sorted(repo_names, key=len, reverse=True):
        if stem == name or stem.startswith(name + "-") or stem.startswith(name + "_"):
            return {repo_names[name]}
    for match in _REPO_LINE_RE.finditer(snippet):
        prefix = match.group(1).rstrip("/")
        for name, root in repo_names.items():
            if prefix == root.rstrip("/") or prefix.startswith(root.rstrip("/") + "/"):
                roots.add(root)
    return roots


def _filter_global_by_repo(items: list[dict], target_roots: set[str], repo_names: dict[str, str]) -> list[dict]:
    kept = []
    for item in items:
        stem = str(item.get("path", "")).replace("remefs://", "").rsplit("/", 1)[-1]
        if stem.endswith(".md"):
            stem = stem[:-3]
        if _DATE_STEM_RE.fullmatch(stem):
            continue
        roots = _global_repo_roots(item, repo_names)
        if target_roots and repo_names and roots and roots.isdisjoint(target_roots):
            continue
        kept.append(item)
    return kept


def _repo_context(cwd: str, prompt: str = "") -> tuple[tuple[str, ...] | None, set[str], dict[str, str]]:
    session_base = os.path.join(_WORKSPACE, "session")
    if not os.path.isdir(session_base):
        return None, set(), {}
    try:
        cwd = (cwd or "").strip() or os.getcwd()
    except OSError:
        return None, set(), {}
    session_dirs = _session_dirs(_WORKSPACE)
    repo_map = _session_repo_map(_WORKSPACE, session_dirs)
    current_repo = _repo_root(cwd)
    repo_names: dict[str, str] = {}
    for root in set(repo_map.values()):
        repo_names.setdefault(os.path.basename(root.rstrip("/")).lower(), root)
    if current_repo:
        repo_names.setdefault(os.path.basename(current_repo.rstrip("/")).lower(), current_repo)
        parent = os.path.dirname(current_repo.rstrip("/"))
        try:
            siblings = os.listdir(parent)
        except OSError:
            siblings = []
        for name in siblings:
            root = os.path.join(parent, name)
            if os.path.exists(os.path.join(root, ".git")):
                repo_names.setdefault(name.lower(), root)
    target_repos = set()
    if current_repo:
        target_repos.add(current_repo)
    target_repos.update(_prompt_repo_roots(prompt, repo_names))
    if not target_repos:
        return None, set(), repo_names
    in_scope = tuple(f"{rel}/" for rel, _, _ in session_dirs if repo_map.get(rel) in target_repos)
    return in_scope, target_repos, repo_names


def _keyword_items(results: list[dict]) -> list[dict]:
    items = []
    metrics = []
    for row in results:
        path = str(row.get("path", "")).replace("remefs://", "")
        if not path.startswith(("session/", "global/")):
            continue
        passages = row.get("passages") or []
        passage = max(passages, key=lambda p: len(p.get("matched_lines") or []), default={})
        items.append(
            {
                "path": path,
                "score": 0.0,
                "line_start": passage.get("start_line", 1),
                "line_end": passage.get("end_line", 1),
                "snippet": passage.get("content", ""),
            }
        )
        metrics.append((float(row.get("score") or 0), float(row.get("coverage") or 0)))
    if not items:
        return []
    top_score = max(score for score, _ in metrics)
    top_coverage = max(coverage for _, coverage in metrics)
    if top_score <= 0 and top_coverage <= 0:
        return items
    return [
        item
        for item, (score, coverage) in zip(items, metrics)
        if (top_score > 0 and score >= top_score * _KEYWORD_MIN_RATIO)
        or (top_coverage > 0 and coverage >= top_coverage * _KEYWORD_MIN_RATIO)
    ]


def _merge_results(vector_results: list[dict], keyword_results: list[dict]) -> list[dict]:
    if not keyword_results:
        return vector_results
    merged = {}
    for rank, row in enumerate(vector_results, 1):
        item = dict(row)
        item["_rrf"] = 1.0 / (_RRF_K + rank)
        merged[str(item.get("path", "")).replace("remefs://", "")] = item
    for rank, row in enumerate(keyword_results, 1):
        path = str(row.get("path", "")).replace("remefs://", "")
        item = merged.setdefault(path, dict(row))
        item["_keyword"] = True
        item["_rrf"] = item.get("_rrf", 0.0) + 1.0 / (_RRF_K + rank)
    return sorted(merged.values(), key=lambda item: item.get("_rrf", 0.0), reverse=True)


def _select(results: list[dict], in_scope_prefixes: tuple[str, ...] | None = None) -> list[dict]:
    in_session: list[dict] = []
    cross_session: list[dict] = []
    other: list[dict] = []
    seen_sessions = set()
    cross_seen = set()
    for item in results:
        try:
            score = float(item.get("score", 0) or 0)
        except (TypeError, ValueError):
            continue
        path = str(item.get("path", "")).replace("remefs://", "")
        keyword = bool(item.get("_keyword"))
        if path.startswith("session/"):
            key = _session_key(path)
            scoped = in_scope_prefixes is None or path.startswith(in_scope_prefixes)
            if scoped:
                if (score >= _MIN_SCORE or keyword) and key not in seen_sessions:
                    in_session.append(item)
                    seen_sessions.add(key)
            elif score >= _CROSS_MIN_SCORE and key not in seen_sessions and key not in cross_seen:
                cross_session.append(item)
                cross_seen.add(key)
        elif path.startswith("global/") and (score >= _GLOBAL_MIN_SCORE or keyword):
            other.append(item)
    picked = in_session[:_MAX_ITEMS]
    if len(picked) < _MAX_ITEMS and cross_session:
        picked = picked + cross_session[: _MAX_ITEMS - len(picked)]
    if len(picked) < _MAX_ITEMS and other:
        picked = picked + other[:1]
    return picked


def _redact(text: str) -> str:
    text = re.sub(r"sk-[A-Za-z0-9_-]{12,}", "sk-***", text)
    if _TOKEN and len(_TOKEN) >= 16:
        text = text.replace(_TOKEN, "***")
    return text


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace") or "{}")
    except ValueError:
        return
    normalized = re.sub(r"\s+", " ", _prompt_text(payload)).strip()
    if len(normalized) < 8 or normalized.startswith("/") or normalized.lower() in _TRIVIAL:
        return

    base = next((_post(u, "/jobs/health_check", {}, 1.5) and u.strip() for u in _CANDIDATES if u.strip()), None)
    if not base:
        return
    query = _query_text(normalized)
    session_data = _post(
        base,
        "/jobs/recall",
        {"query": query, "limit": _SESSION_FETCH_LIMIT, "refresh": False, "path_prefixes": ["remefs://session/"]},
        6,
    )
    global_data = _post(
        base,
        "/jobs/recall",
        {"query": query, "limit": _GLOBAL_FETCH_LIMIT, "refresh": False, "path_prefixes": ["remefs://global/"]},
        6,
    )
    if not (session_data and session_data.get("success")) and not (global_data and global_data.get("success")):
        return
    cwd = payload.get("cwd") if isinstance(payload.get("cwd"), str) else ""
    in_scope_prefixes, target_roots, repo_names = _repo_context(cwd, normalized)
    session_vec = ((session_data or {}).get("metadata") or {}).get("results") or []
    global_vec = _filter_global_by_repo(
        ((global_data or {}).get("metadata") or {}).get("results") or [], target_roots, repo_names
    )
    if _is_lexical_query(normalized):
        keyword_data = _post(
            base,
            "/jobs/search",
            {"query": query, "limit": 20, "context_lines": 2},
            6,
        )
        if keyword_data and keyword_data.get("success"):
            keyword_results = _keyword_items((keyword_data.get("metadata") or {}).get("results") or [])
            kw_session = [k for k in keyword_results if k["path"].startswith("session/")]
            kw_global = _filter_global_by_repo(
                [k for k in keyword_results if k["path"].startswith("global/")], target_roots, repo_names
            )
            results = _merge_results(session_vec, kw_session) + _merge_results(global_vec, kw_global)
        else:
            results = session_vec + global_vec
    else:
        results = session_vec + global_vec
    picked = _select(results, in_scope_prefixes)
    if not picked:
        return

    lines = ["<reme-recall>", _HEADER]
    for i, item in enumerate(picked, 1):
        path = str(item.get("path", "")).replace("remefs://", "")
        loc = f"{path}:{item.get('line_start')}-{item.get('line_end')}"
        seg = str(item.get("snippet") or "")
        score = f"{item.get('score', 0):.2f}" if item.get("score") else ("BM25" if item.get("_keyword") else "0.00")
        lines.append(f"{i}. [{loc}] {score} — {_summary(seg, _SUMMARY_CHARS)}")
    lines.append("</reme-recall>")
    block = _redact("\n".join(lines))
    print(json.dumps({"hookSpecificOutput": {"additionalContext": block}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
