"""Context usage persistence and the read-only ReMe status job."""

import logging
from types import SimpleNamespace

from reme_app.core.paths import Paths
from reme_app.schema.config import Workspace

from reme.plugins.context.components.agent.context import ContextAgent
from reme.plugins.context.components.agent.usage import read_usage, record_usage


async def test_status_reports_usage_documents_and_storage(make_app):
    async with make_app(
        None,
        plugins=["file-system", "context"],
        jobs={"status": {"steps": [{"backend": "reme_status_step"}]}},
    ) as app:
        root = app.paths.workspace
        (root / "global").mkdir(parents=True, exist_ok=True)
        (root / "global/note.md").write_text("hello", encoding="utf-8")
        (root / "session").mkdir(parents=True, exist_ok=True)
        (root / "session/SUMMARY.md").write_text("summary", encoding="utf-8")
        record_usage(app.paths, "auto_memory", {"input_tokens": 10, "output_tokens": 5})
        record_usage(app.paths, "auto_dream", {"input_tokens": 3, "output_tokens": 2})

        result = await app.call("status")
        assert result.success, result.metadata
        answer = result.answer
        assert answer["usage"]["available"] is True
        assert answer["usage"]["total"] == {
            "calls": 2,
            "input_tokens": 13,
            "output_tokens": 7,
            "total_tokens": 20,
        }
        assert answer["usage"]["today"]["total_tokens"] == 20
        assert answer["usage"]["by_agent"]["auto_memory"]["total_tokens"] == 15
        assert answer["documents"]["total"] == 2
        assert answer["documents"]["summaries"] == 1
        assert answer["documents"]["global"] == 1
        assert answer["documents"]["session"] == 1
        assert answer["documents"]["updated_today"] == 2
        assert answer["storage"]["workspace_bytes"] > 0
        assert answer["storage"]["global_bytes"] > 0
        assert answer["storage"]["session_bytes"] > 0
        assert answer["vector"] == {"available": False}


async def test_context_reply_records_model_usage(tmp_path):
    paths = Paths.resolve("reme", Workspace(root=str(tmp_path)))

    class Wrapper:
        async def reply(self, query, **kwargs):
            assert query == "question"
            assert kwargs["injected_job_kwargs"]["_context_agent"] == "auto_memory"
            return {"result": "ok", "usage": {"input_tokens": 4, "output_tokens": 6}}

    agent = SimpleNamespace(
        name="auto_memory",
        agent_wrapper=Wrapper(),
        paths=paths,
        logger=logging.getLogger("test-status"),
    )
    run = SimpleNamespace(run_id="run-1", query="question", allowed=None)
    reply = await ContextAgent._reply(agent, run)
    assert reply["result"] == "ok"
    usage = read_usage(paths)
    assert usage["total"] == {"calls": 1, "input_tokens": 4, "output_tokens": 6, "total_tokens": 10}
    assert usage["by_agent"]["auto_memory"]["total_tokens"] == 10


async def test_documents_lists_only_markdown_under_document_roots(make_app):
    async with make_app(
        None,
        plugins=["file-system", "context"],
        jobs={
            "status": {"steps": [{"backend": "reme_status_step"}]},
            "documents": {"steps": [{"backend": "reme_documents_step"}]},
        },
    ) as app:
        root = app.paths.workspace
        for relative in (
            "global/SUMMARY.md",
            "global/topic.md",
            "session/kimi/s1/note.md",
            "indexes/private.md",
        ):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("body", encoding="utf-8")

        result = await app.call("documents")
        assert result.success, result.metadata
        assert [item["name"] for item in result.answer["items"]] == ["global", "session", "project", "plugin"]

        global_items = await app.call("documents", path="remefs://global")
        assert [item["name"] for item in global_items.answer["items"]] == ["SUMMARY.md", "topic.md"]
        assert all(item["kind"] == "file" for item in global_items.answer["items"])
        summary = global_items.answer["items"][0]
        assert summary["summary"] == "body"
        topic = global_items.answer["items"][1]
        assert "description" not in topic and "tags" not in topic

        forbidden = await app.call("documents", path="remefs://indexes")
        assert not forbidden.success
        traversal = await app.call("documents", path="remefs://../etc")
        assert not traversal.success
