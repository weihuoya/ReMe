#!/usr/bin/env python3
"""UserPromptSubmit recall hook for ReMe 0.5 `reme5` (calls /jobs/recall over HTTP)."""

import json
import os
import re
import sys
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
_HEADER = "The following are clues recalled from ReMe history (may be outdated; rely on the current repository and actual test results):"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_MIN_SCORE = float(os.environ.get("REME_RECALL_HOOK_MIN_SCORE", "0.55") or 0.55)
_GLOBAL_MIN_SCORE = float(os.environ.get("REME_RECALL_HOOK_GLOBAL_MIN_SCORE", "0.60") or 0.60)
_MAX_ITEMS = 2
_FETCH_LIMIT = 10
_QUERY_CHARS = 800
_SUMMARY_CHARS = 200
_RRF_K = 60
_KEYWORD_MIN_RATIO = 0.5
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
    start = next((i for i, line in enumerate(lines) if line.strip()), None)
    if start is None or lines[start].strip() != "---":
        return text
    for end in range(start + 1, len(lines)):
        if lines[end].strip() == "---":
            return "\n".join(lines[end + 1 :])
    return text


def _summary(text: str, limit: int = 110) -> str:
    text = _strip_frontmatter(text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and ln.strip() != "---"]
    body = " ".join(lines)
    body = re.sub(r"description:\s*'?", "", body, count=1)
    body = re.sub(r"\s+", " ", body).strip("'\" ")
    return body[:limit] + ("..." if len(body) > limit else "")


def _is_lexical_query(text: str) -> bool:
    return bool(_LEXICAL_RE.search(text))


def _session_key(path: str) -> str:
    parts = path.replace("remefs://", "").split("/")
    return "/".join(parts[:3]) if len(parts) >= 3 and parts[0] == "session" else path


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


def _select(results: list[dict]) -> list[dict]:
    session: list[dict] = []
    other: list[dict] = []
    seen_sessions = set()
    for item in results:
        try:
            score = float(item.get("score", 0) or 0)
        except (TypeError, ValueError):
            continue
        path = str(item.get("path", "")).replace("remefs://", "")
        keyword = bool(item.get("_keyword"))
        if path.startswith("session/"):
            key = _session_key(path)
            if (score >= _MIN_SCORE or keyword) and key not in seen_sessions:
                session.append(item)
                seen_sessions.add(key)
        elif path.startswith("global/") and (score >= _GLOBAL_MIN_SCORE or keyword):
            other.append(item)
    picked = session[:_MAX_ITEMS]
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
    data = _post(base, "/jobs/recall", {"query": normalized[:_QUERY_CHARS], "limit": _FETCH_LIMIT, "refresh": False}, 6)
    if not data or not data.get("success"):
        return
    results = (data.get("metadata") or {}).get("results") or []
    if _is_lexical_query(normalized):
        keyword_data = _post(
            base,
            "/jobs/search",
            {"query": normalized[:_QUERY_CHARS], "limit": _FETCH_LIMIT, "context_lines": 2},
            6,
        )
        if keyword_data and keyword_data.get("success"):
            keyword_results = _keyword_items((keyword_data.get("metadata") or {}).get("results") or [])
            results = _merge_results(results, keyword_results)
    picked = _select(results)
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
