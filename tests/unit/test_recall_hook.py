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
                        "score": 0.6,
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
    calls = []

    def post(_base, path, _body, _timeout):
        calls.append(path)
        if path == "/jobs/health_check":
            return {"success": True}
        if path == "/jobs/recall":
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
    assert calls == ["/jobs/health_check", "/jobs/recall", "/jobs/search"]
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
