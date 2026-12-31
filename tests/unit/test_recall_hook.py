"""ReMe UserPromptSubmit hook rendering from structured recall results."""

import io
import json
from types import SimpleNamespace

from scripts import reme_recall_hook as hook
from scripts import reme_recall_quality as quality


def test_hook_uses_metadata_snippet_without_parsing_answer(monkeypatch, capsys):
    payload = {"prompt": "请显示这次 ReMe 召回使用的正确片段"}

    def post(_base, path, _body, _timeout):
        if path == "/jobs/health_check":
            return {"success": True}
        return {
            "success": True,
            "answer": "remefs://global/old.md\n这段正文包含 remefs://global/target.md 但不是目标片段",
            "metadata": {
                "results": [
                    {
                        "path": "remefs://global/target.md",
                        "score": 0.66,
                        "line_start": 3,
                        "line_end": 5,
                        "snippet": "来自结构化字段的正确片段",
                    }
                ]
            },
        }

    monkeypatch.setattr(hook, "_CANDIDATES", ["local"])
    monkeypatch.setattr(hook, "_post", post)
    monkeypatch.setattr(hook.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(json.dumps(payload).encode())))
    hook.main()
    output = json.loads(capsys.readouterr().out)
    context = output["hookSpecificOutput"]["additionalContext"]
    assert "来自结构化字段的正确片段" in context
    assert "这段正文包含" not in context


def test_hook_hybrid_main_calls_search_and_renders_keyword_only_result(monkeypatch, capsys):
    payload = {"prompt": "核对 message_sha256 的召回"}
    monkeypatch.setattr(hook, "_repo_context", lambda _cwd, _prompt: (None, set(), {}))
    calls = []

    def post(_base, path, body, _timeout):
        calls.append(path)
        if path == "/jobs/health_check":
            return {"success": True}
        if path == "/jobs/recall":
            if body.get("path_prefixes") == ["remefs://session/"]:
                return {
                    "success": True,
                    "metadata": {
                        "results": [
                            {
                                "path": "session/kimi/one/a.md",
                                "score": 0.7,
                                "snippet": "向量证据",
                                "line_start": 1,
                                "line_end": 2,
                            }
                        ]
                    },
                }
            assert body.get("path_prefixes") == ["remefs://global/"]
            return {"success": True, "metadata": {"results": []}}
        assert path == "/jobs/search"
        return {
            "success": True,
            "metadata": {
                "results": [
                    {
                        "path": "remefs://session/kimi/two/b.md",
                        "passages": [{"start_line": 8, "end_line": 9, "matched_lines": [8], "content": "关键词证据"}],
                    }
                ]
            },
        }

    monkeypatch.setattr(hook, "_CANDIDATES", ["local"])
    monkeypatch.setattr(hook, "_post", post)
    monkeypatch.setattr(hook.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(json.dumps(payload).encode())))
    hook.main()
    context = json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]
    assert calls == ["/jobs/health_check", "/jobs/recall", "/jobs/recall", "/jobs/search"]
    assert "向量证据" in context and "关键词证据" in context
    assert "BM25" in context


def test_hook_dedups_sessions_before_global_fallback():
    results = [
        {"path": "remefs://session/kimi/one/a.md", "score": 0.8},
        {"path": "remefs://session/kimi/one/b.md", "score": 0.7},
        {"path": "remefs://session/kimi/two/a.md", "score": 0.6},
        {"path": "remefs://global/preferences.md", "score": 0.65},
    ]
    picked = hook._select(results)
    assert [row["path"] for row in picked] == [
        "remefs://session/kimi/one/a.md",
        "remefs://session/kimi/two/a.md",
    ]
    assert [row["path"] for row in hook._select(results[:1] + results[3:])] == [
        "remefs://session/kimi/one/a.md",
        "remefs://global/preferences.md",
    ]


def test_hook_hybrid_uses_rrf_and_keyword_evidence_without_cosine_threshold():
    vector = [
        {"path": "session/kimi/one/a.md", "score": 0.7, "snippet": "vector"},
        {"path": "session/kimi/two/b.md", "score": 0.65, "snippet": "both"},
    ]
    keyword = [
        {"path": "session/kimi/two/b.md", "score": 0.0, "snippet": "keyword"},
        {"path": "global/exact.md", "score": 0.0, "snippet": "exact"},
    ]
    merged = hook._merge_results(vector, keyword)
    assert merged[0]["path"] == "session/kimi/two/b.md"
    assert merged[0]["snippet"] == "both"
    picked = hook._select(merged)
    assert [row["path"] for row in picked] == ["session/kimi/two/b.md", "session/kimi/one/a.md"]
    assert hook._select([merged[0], merged[-1]])[-1]["path"] == "global/exact.md"


def test_hook_keyword_items_adapt_strongest_passage_and_memory_scope():
    rows = [
        {
            "path": "remefs://session/kimi/one/topic.md",
            "passages": [
                {"start_line": 2, "end_line": 3, "matched_lines": [2], "content": "later"},
                {"start_line": 8, "end_line": 10, "matched_lines": [8, 9], "content": "strongest"},
            ],
        },
        {"path": "remefs://project/ignored/topic.md", "passages": []},
    ]
    assert hook._keyword_items(rows) == [
        {
            "path": "session/kimi/one/topic.md",
            "score": 0.0,
            "line_start": 8,
            "line_end": 10,
            "snippet": "strongest",
        }
    ]


def test_hook_lexical_query_detection():
    assert not hook._is_lexical_query("请总结之前的协作偏好")
    for query in ("检查 `/storage/work/a.py`", "升级到 2.11.1", "核对 message_sha256", "排查错误码 404"):
        assert hook._is_lexical_query(query), query


def test_recall_quality_report_counts_relevance_and_duplicate_sessions():
    samples = [
        {"prompt": "one", "expected_sessions": ["one"]},
        {"prompt": "two", "expected_sessions": ["two"]},
    ]
    contexts = {
        "one": "1. [session/kimi/one/a.md:1-2] 0.7 — a\n2. [session/kimi/one/b.md:1-2] 0.6 — b",
        "two": "1. [session/kimi/two/a.md:1-2] 0.7 — a\n2. [global/preferences.md:1-2] 0.6 — b",
    }
    report = quality.evaluate(samples, contexts.__getitem__)
    assert report["total_results"] == 4
    assert report["relevant_results"] == 3
    assert report["relevant_ratio"] == 0.75
    assert report["prompts_with_relevant"] == 2
    assert report["duplicate_sessions"] == 1


def test_hook_summary_strips_yaml_frontmatter():
    text = "---\ndescription: 测试描述\nmemory_tags:\n- kimi-code\n- reme\n---\n# 标题\n\n正文结论。"
    summary = hook._summary(text)
    assert summary == "# 标题 正文结论。"
    assert "memory_tags" not in summary and "description" not in summary


def test_hook_keyword_items_filters_weak_relative_matches():
    rows = [
        {
            "path": "remefs://session/kimi/one/a.md",
            "score": 14.0,
            "coverage": 7.0,
            "passages": [{"start_line": 1, "end_line": 2, "matched_lines": [1, 2], "content": "相关"}],
        },
        {
            "path": "remefs://session/kimi/two/b.md",
            "score": 5.0,
            "coverage": 2.5,
            "passages": [{"start_line": 3, "end_line": 4, "matched_lines": [3], "content": "弱相关"}],
        },
        {
            "path": "remefs://session/kimi/three/c.md",
            "score": 4.0,
            "coverage": 3.6,
            "passages": [{"start_line": 5, "end_line": 6, "matched_lines": [5], "content": "覆盖度高"}],
        },
    ]
    assert [item["path"] for item in hook._keyword_items(rows)] == [
        "session/kimi/one/a.md",
        "session/kimi/three/c.md",
    ]


def test_hook_queries_session_and_global_pools_separately(monkeypatch, capsys):
    monkeypatch.setattr(hook, "_repo_context", lambda _cwd, _prompt: (None, set(), {}))
    bodies = []

    def post(_base, path, body, _timeout):
        if path == "/jobs/health_check":
            return {"success": True}
        bodies.append(body)
        if body["path_prefixes"] == ["remefs://session/"]:
            return {
                "success": True,
                "metadata": {
                    "results": [
                        {
                            "path": "remefs://session/kimi/one/a.md",
                            "score": 0.56,
                            "snippet": "会话结论",
                            "line_start": 2,
                            "line_end": 4,
                        }
                    ]
                },
            }
        return {
            "success": True,
            "metadata": {
                "results": [
                    {
                        "path": "remefs://global/procedure/low.md",
                        "score": 0.55,
                        "snippet": "低分全局",
                        "line_start": 1,
                        "line_end": 2,
                    },
                    {
                        "path": "remefs://global/pref.md",
                        "score": 0.7,
                        "snippet": "全局偏好",
                        "line_start": 1,
                        "line_end": 3,
                    },
                ]
            },
        }

    monkeypatch.setattr(hook, "_CANDIDATES", ["local"])
    monkeypatch.setattr(hook, "_post", post)
    monkeypatch.setattr(
        hook.sys,
        "stdin",
        SimpleNamespace(buffer=io.BytesIO(json.dumps({"prompt": "请回顾之前的协作约定内容"}).encode())),
    )
    hook.main()
    context = json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]
    assert [b["path_prefixes"] for b in bodies] == [["remefs://session/"], ["remefs://global/"]]
    assert "会话结论" in context and "全局偏好" in context and "低分全局" not in context


def test_hook_query_text_keeps_tail_for_long_prompts():
    text = "前" * 700 + "中间" * 200 + "尾" * 200
    query = hook._query_text(text)
    assert len(query) <= hook._QUERY_CHARS
    assert query.startswith("前") and query.endswith("尾" * 200)


def _build_scoped_workspace(tmp_path, monkeypatch):
    buildenv = tmp_path / "buildenv"
    repo_a = buildenv / "repoA"
    repo_b = buildenv / "repoB"
    (repo_a / ".git").mkdir(parents=True)
    (repo_b / ".git").mkdir(parents=True)
    (repo_a / "sub").mkdir()

    sessions_root = tmp_path / "sessions"
    workspace = tmp_path / "workspace"
    state_dirs = {"s1": sessions_root / "wd_a_1" / "session_a1", "s2": sessions_root / "wd_b_1" / "session_b1"}
    cwds = {"s1": str(repo_a / "sub"), "s2": str(repo_b)}
    for sid, st_dir in state_dirs.items():
        st_dir.mkdir(parents=True)
        (st_dir / "state.json").write_text(json.dumps({"cwd": cwds[sid]}), encoding="utf-8")
        note_dir = workspace / "session" / "kimi" / sid
        note_dir.mkdir(parents=True)
        (note_dir / "topic.md").write_text("# note\n", encoding="utf-8")
        res_dir = workspace / "resource" / "kimi" / sid
        res_dir.mkdir(parents=True)
        rel = f"{st_dir.parent.name}/{st_dir.name}/agents/main/wire.jsonl"
        (res_dir / "meta.json").write_text(json.dumps({"path": rel, "root": str(sessions_root)}), encoding="utf-8")
    monkeypatch.setattr(hook, "_WORKSPACE", str(workspace))
    monkeypatch.setattr(hook, "_REPO_CACHE_PATH", str(tmp_path / "cache" / "session-repos.json"))
    hook._REPO_ROOT_CACHE.clear()
    return repo_a, repo_b, state_dirs


def test_repo_context_scopes_to_current_and_prompt_referenced_repos(tmp_path, monkeypatch):
    repo_a, repo_b, _ = _build_scoped_workspace(tmp_path, monkeypatch)
    ra = hook._repo_root(str(repo_a))
    rb = hook._repo_root(str(repo_b))

    in_scope, target_roots, _ = hook._repo_context(str(repo_a / "sub"), "当前仓库升级一下")
    assert in_scope == ("session/kimi/s1/",)
    assert target_roots == {ra}

    in_scope, target_roots, _ = hook._repo_context(str(repo_a), f"结合 {repo_b} 一起改")
    assert in_scope == ("session/kimi/s1/", "session/kimi/s2/")
    assert target_roots == {ra, rb}

    _, target_roots, _ = hook._repo_context(str(repo_a), "repoBcd repoB_x 只是子串")
    assert target_roots == {ra}


def test_session_repo_map_caches_and_rebuilds_when_session_dir_added(tmp_path, monkeypatch):
    repo_a, repo_b, state_dirs = _build_scoped_workspace(tmp_path, monkeypatch)
    hook._repo_context(str(repo_a), "")

    (state_dirs["s1"] / "state.json").write_text(json.dumps({"cwd": str(repo_b)}), encoding="utf-8")
    in_scope, _, _ = hook._repo_context(str(repo_a), "")
    assert in_scope == ("session/kimi/s1/",)

    note_dir = hook.os.path.join(hook._WORKSPACE, "session", "kimi", "s3")
    hook.os.makedirs(note_dir)
    st3 = state_dirs["s1"].parent / "session_c3"
    st3.mkdir()
    (st3 / "state.json").write_text(json.dumps({"cwd": str(repo_a)}), encoding="utf-8")
    res3 = hook.os.path.join(hook._WORKSPACE, "resource", "kimi", "s3")
    hook.os.makedirs(res3)
    with open(hook.os.path.join(res3, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"path": "wd_a_1/session_c3/agents/main/wire.jsonl", "root": str(state_dirs["s1"].parents[1])}, f)
    hook.os.utime(hook.os.path.join(hook._WORKSPACE, "session", "kimi"), ns=(1, 1))
    in_scope, _, _ = hook._repo_context(str(repo_a), "")
    assert in_scope == ("session/kimi/s3/",)


def test_repo_context_returns_unscoped_when_workspace_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(hook, "_WORKSPACE", str(tmp_path / "missing"))
    assert hook._repo_context("/anywhere", "prompt") == (None, set(), {})


def test_global_repo_filter_scopes_repo_notes_and_drops_date_indexes():
    repo_names = {"idroid": "/r/iDroid", "rocknix": "/r/rocknix", "gpui-component": "/r/gpui-component"}
    target = {"/r/rocknix"}
    tagged_other = {
        "path": "global/daily/2026-12-27/idroid-rebase-upstream-main.md",
        "snippet": "---\nmemory_tags:\n- idroid\n---\n# iDroid rebase",
    }
    tagged_target = {
        "path": "global/daily/2026-12-04/rocknix-rebase-upstream.md",
        "snippet": "---\nmemory_tags:\n- rocknix\n---\n# rocknix rebase",
    }
    filename_target = {"path": "global/rocknix-notes.md", "snippet": "无标签正文"}
    generic = {"path": "global/procedure/git-rebase.md", "snippet": "---\nmemory_tags:\n- git\n---\n通用流程"}
    date_index = {"path": "global/daily/2026-12-04.md", "snippet": "6 note(s) today."}
    kept = hook._filter_global_by_repo(
        [tagged_other, tagged_target, filename_target, generic, date_index], target, repo_names
    )
    assert kept == [tagged_target, filename_target, generic]
    assert hook._global_repo_roots(
        {"path": "x.md", "snippet": "memory_tags: ['gpui-component', 'idroid']"}, repo_names
    ) == {"/r/gpui-component", "/r/iDroid"}


def test_select_prioritizes_in_scope_and_gates_cross_repo():
    in_scope = ("session/kimi/mine1/", "session/kimi/mine2/")
    results = [
        {"path": "session/kimi/other/hi1.md", "score": 0.90},
        {"path": "session/kimi/other/hi2.md", "score": 0.85},
        {"path": "session/kimi/mine1/a.md", "score": 0.56},
        {"path": "session/kimi/mine2/b.md", "score": 0.57},
    ]
    picked = hook._select(results, in_scope)
    assert [r["path"] for r in picked] == ["session/kimi/mine1/a.md", "session/kimi/mine2/b.md"]

    # Cross repo needs >= _CROSS_MIN_SCORE, even with BM25 keyword flag.
    cross = [
        {"path": "session/kimi/other/mid.md", "score": 0.66},
        {"path": "session/kimi/other/bm25.md", "score": 0.0, "_keyword": True},
        {"path": "global/generic.md", "score": 0.66},
    ]
    assert [r["path"] for r in hook._select(cross, in_scope)] == ["global/generic.md"]
    strong_cross = [
        {"path": "session/kimi/mine1/a.md", "score": 0.60},
        {"path": "session/kimi/other/strong.md", "score": 0.74},
    ]
    assert [r["path"] for r in hook._select(strong_cross, in_scope)] == [
        "session/kimi/mine1/a.md",
        "session/kimi/other/strong.md",
    ]


def test_hook_main_passes_payload_cwd_and_filters_cross_repo(monkeypatch, capsys):
    seen = {}

    def fake_scope(cwd, prompt):
        seen["args"] = (cwd, prompt)
        return ("session/kimi/mine/",), {"/r/mine"}, {}

    monkeypatch.setattr(hook, "_repo_context", fake_scope)
    monkeypatch.setattr(hook, "_filter_global_by_repo", lambda items, _t, _n: items)

    def post(_base, path, body, _timeout):
        if path == "/jobs/health_check":
            return {"success": True}
        if path == "/jobs/recall" and body["path_prefixes"] == ["remefs://session/"]:
            return {
                "success": True,
                "metadata": {
                    "results": [
                        {"path": "session/kimi/other/weak.md", "score": 0.62, "snippet": "别仓库弱相关"},
                        {"path": "session/kimi/mine/note.md", "score": 0.57, "snippet": "本仓库笔记"},
                    ]
                },
            }
        if path == "/jobs/recall":
            return {
                "success": True,
                "metadata": {"results": [{"path": "global/g.md", "score": 0.75, "snippet": "全局补充"}]},
            }
        raise AssertionError(path)

    monkeypatch.setattr(hook, "_CANDIDATES", ["local"])
    monkeypatch.setattr(hook, "_post", post)
    monkeypatch.setattr(
        hook.sys,
        "stdin",
        SimpleNamespace(
            buffer=io.BytesIO(json.dumps({"prompt": "rebase到上游最新修改然后应用我的修改", "cwd": "/r/mine"}).encode())
        ),
    )
    hook.main()
    context = json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]
    assert seen["args"] == ("/r/mine", "rebase到上游最新修改然后应用我的修改")
    assert "本仓库笔记" in context and "全局补充" in context and "别仓库弱相关" not in context


def test_recall_quality_supports_expected_paths_and_forbidden_sessions():
    samples = [
        {
            "prompt": "one",
            "expected_sessions": [],
            "expected_paths": ["IDROID"],
            "forbidden_sessions": ["session_bad"],
        }
    ]
    report = quality.evaluate(samples, lambda _p: "1. [global/daily/idroid-rebase.md:1-2] 0.8 — ok")
    assert report["relevant_ratio"] == 1.0 and report["forbidden_hits"] == 0
    report = quality.evaluate(samples, lambda _p: "1. [session/kimi/session_bad/a.md:1-2] 0.8 — bad")
    assert report["relevant_ratio"] == 0.0 and report["forbidden_hits"] == 1
