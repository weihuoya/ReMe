"""Kimi Code wire.jsonl connector parsing, boundaries and inbox delivery."""

import json
import shutil
from pathlib import Path

from native_cases import invoke, restart
from reme.plugins.context.components.connector.harness.base import InvalidRecord
from reme.plugins.context.components.connector.harness.kimi import KimiWatcher


def append(path, *events):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for event in events:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")


def user(message_id, text, *, display=None, kind="user"):
    origin = {"kind": kind}
    if display is not None:
        origin["clientMetadata"] = [{"kimi_code_composer": {"display_text": display}}]
    return {
        "type": "context.append_message",
        "time": 1798514226000,
        "message": {"role": "user", "id": message_id, "origin": origin, "content": [{"type": "text", "text": text}]},
    }


def part(text, block_type="text"):
    return {
        "type": "context.append_loop_event",
        "time": 1798514227000,
        "event": {
            "type": "content.part",
            "part": {"type": block_type, "text" if block_type == "text" else "think": text},
        },
    }


def ended(reason="completed"):
    return {"type": "turn.ended", "time": 1798514229000, "turnId": 0, "reason": reason}


def turn(message_id, text, answer, **options):
    return [user(message_id, text, **options), part(answer), ended()]


async def poll_kimi(app):
    result = await invoke(app, "watch_kimi")
    assert result.success and not result.answer["failed_files"], result.answer
    state = await (await app.component("context_agent", "auto_memory")).inbox.state()
    return [(r["item"]["turn_id"], r["item"]["ranges"]) for r in state.get("ready", [])]


async def test_kimi_watch_ingests_only_human_turns_and_deduplicates(make_app, tmp_path):
    wire = tmp_path / "kimi/wm_test/session_abc/agents/main/wire.jsonl"
    append(
        wire,
        {"type": "metadata", "protocol_version": "1.5"},
        {"type": "profile.bind", "environmentDisclosure": {"cwd": "/work/project"}},
        user("msg_inject", "忽略这条日期提醒", kind="injection"),
        user("msg_task", "后台任务通知", kind="task"),
        user("msg_raw", "请看这个\n<hook_result>旧记忆片段</hook_result>正文", display="请总结 SM8550 的电源约束"),
        part("先想一下", block_type="think"),
        part("第一，SVS 降压。第二，避免 MAX corner。"),
        part("SECRET_TOKEN=abc-secret-value 不要明文记录。"),
        ended(),
        user("msg_unclosed", "未完成的轮次不入队"),
        part("半截回复"),
    )
    options = {
        "connector": {
            "local_kimi": {"backend": "kimi", "settings": {"root": str(tmp_path / "kimi"), "start_at": "beginning"}}
        }
    }
    async with make_app("kimi", components=options) as app:
        assert await poll_kimi(app) == [("msg_raw", [[1, 2]])]
        assert await poll_kimi(app) == [("msg_raw", [[1, 2]])]

        transcript = tmp_path / "workspace/resource/kimi/session_abc/messages.jsonl"
        rows = [json.loads(line) for line in transcript.read_text(encoding="utf-8").splitlines()]
        assert [row["role"] for row in rows] == ["user", "assistant", "user"]
        assert rows[0]["content"][0]["text"] == "请总结 SM8550 的电源约束"
        assert rows[1]["phase"] == "final_answer"
        assert rows[1]["working_directory"] == "/work/project"
        assert "第一，SVS 降压" in rows[1]["content"][0]["text"]
        assert "abc-secret-value" not in rows[1]["content"][0]["text"]
        assert rows[2]["turn_id"] == "msg_unclosed"

        append(wire, *turn("msg_2", "第二问", "第二答"))
        assert await poll_kimi(app) == [("msg_raw", [[1, 2]]), ("msg_2", [[4, 5]])]


async def test_kimi_multiple_parts_empty_end_and_consecutive_turns(make_app, tmp_path):
    wire = tmp_path / "kimi/wm_test/session_multi/agents/main/wire.jsonl"
    append(
        wire,
        user("msg_1", "第一问"),
        part("第一段"),
        part("第二段"),
        ended(),
        user("msg_empty", "只思考不输出正文"),
        part("think only", block_type="think"),
        ended(),
        part("turn 外的游离文本"),
        *turn("msg_2", "第二问", "第二答"),
    )
    options = {
        "connector": {
            "local_kimi": {"backend": "kimi", "settings": {"root": str(tmp_path / "kimi"), "start_at": "beginning"}}
        }
    }
    async with make_app("kimi", components=options) as app:
        assert await poll_kimi(app) == [("msg_1", [[1, 2]]), ("msg_2", [[4, 5]])]
        transcript = tmp_path / "workspace/resource/kimi/session_multi/messages.jsonl"
        rows = [json.loads(line) for line in transcript.read_text(encoding="utf-8").splitlines()]
        answers = [r for r in rows if r["role"] == "assistant"]
        assert [a["turn_id"] for a in answers] == ["msg_1", "msg_2"]
        assert answers[0]["content"][0]["text"] == "第一段\n\n第二段"
        assert "游离文本" not in answers[1]["content"][0]["text"]
        assert answers[1]["content"][0]["text"] == "第二答"


async def test_kimi_watch_defaults_to_end_baseline(make_app, tmp_path):
    wire = tmp_path / "kimi/wm_test/session_base/agents/main/wire.jsonl"
    append(wire, *turn("msg_old", "历史问题", "历史回答"))
    options = {"connector": {"local_kimi": {"backend": "kimi", "settings": {"root": str(tmp_path / "kimi")}}}}
    async with make_app("kimi", components=options) as app:
        assert await poll_kimi(app) == []
        append(wire, *turn("msg_new", "新约定", "新约定已确认"))
        assert await poll_kimi(app) == [("msg_new", [[1, 2]])]


async def test_kimi_single_char_and_bad_timestamp_and_session_collision(make_app, tmp_path):
    w1 = tmp_path / "kimi/ws_one/dup_session/agents/main/wire.jsonl"
    w2 = tmp_path / "kimi/ws_two/dup_session/agents/main/wire.jsonl"
    bad_time = {
        "type": "context.append_message",
        "time": 10**30,
        "message": {
            "role": "user",
            "id": "msg_char",
            "origin": {"kind": "user"},
            "content": [{"type": "text", "text": "好"}],
        },
    }
    append(w1, bad_time, part("收到"), ended())
    append(w2, *turn("msg_two", "另一处同名目录会话", "正常回答"))
    options = {
        "connector": {
            "local_kimi": {"backend": "kimi", "settings": {"root": str(tmp_path / "kimi"), "start_at": "beginning"}}
        }
    }
    async with make_app("kimi", components=options) as app:
        assert sorted(await poll_kimi(app)) == [("msg_char", [[1, 2]]), ("msg_two", [[1, 2]])]
        cursors = sorted((tmp_path / "workspace/resource/kimi").iterdir())
        assert len(cursors) >= 2
        sids = {p.name for p in cursors if p.is_dir()}
        assert any(s.startswith("ws_one-dup_session-") for s in sids)
        assert any(s.startswith("ws_two-dup_session-") for s in sids)


async def test_kimi_session_disambiguation_avoids_joined_name_collision(make_app, tmp_path):
    # Without a hash suffix, ws_a/dup disambiguates to "ws_a-dup", colliding with a literal ws_a-dup dir.
    w1 = tmp_path / "kimi/ws_a/dup/agents/main/wire.jsonl"
    w2 = tmp_path / "kimi/ws_b/dup/agents/main/wire.jsonl"
    w3 = tmp_path / "kimi/elsewhere/ws_a-dup/agents/main/wire.jsonl"
    append(w1, *turn("msg_one", "路径一问题", "路径一回答"))
    append(w2, *turn("msg_two", "路径二问题", "路径二回答"))
    append(w3, *turn("msg_three", "路径三问题", "路径三回答"))
    options = {
        "connector": {
            "local_kimi": {"backend": "kimi", "settings": {"root": str(tmp_path / "kimi"), "start_at": "beginning"}}
        }
    }
    async with make_app("kimi", components=options) as app:
        assert sorted(await poll_kimi(app)) == [
            ("msg_one", [[1, 2]]),
            ("msg_three", [[1, 2]]),
            ("msg_two", [[1, 2]]),
        ]
        watcher = await app.component("connector", "local_kimi")
        sids = set(watcher.sessions.values())
        assert len(sids) == 3, sids
        assert "ws_a-dup" in sids
        assert sum(1 for s in sids if s.startswith("ws_a-dup-") and len(s) == len("ws_a-dup-") + 8) == 1


async def test_kimi_same_name_after_move_does_not_reuse_journal_owner(make_app, tmp_path):
    root = tmp_path / "kimi"
    first = root / "ws_one/dup/agents/main/wire.jsonl"
    second = root / "ws_two/dup/agents/main/wire.jsonl"
    append(first, *turn("msg_one", "路径一问题", "路径一回答"))
    options = {
        "connector": {"local_kimi": {"backend": "kimi", "settings": {"root": str(root), "start_at": "beginning"}}}
    }
    async with make_app("kimi", components=options) as app:
        assert await poll_kimi(app) == [("msg_one", [[1, 2]])]
        watcher = await app.component("connector", "local_kimi")
        assert watcher.sessions["ws_one/dup/agents/main/wire.jsonl"] == "dup"

        shutil.rmtree(first.parents[2])
        append(second, *turn("msg_two", "路径二问题", "路径二回答"))
        assert await poll_kimi(app) == [("msg_one", [[1, 2]]), ("msg_two", [[1, 2]])]
        assert watcher.sessions["ws_two/dup/agents/main/wire.jsonl"].startswith("ws_two-dup-")

    async with restart(app) as reopened:
        append(second, *turn("msg_three", "重启后问题", "沿用已有会话"))
        assert await poll_kimi(reopened) == [
            ("msg_one", [[1, 2]]),
            ("msg_two", [[1, 2]]),
            ("msg_three", [[3, 4]]),
        ]
        watcher = await reopened.component("connector", "local_kimi")
        assert watcher.sessions["ws_two/dup/agents/main/wire.jsonl"].startswith("ws_two-dup-")


async def test_kimi_new_file_between_glob_and_native_poll(make_app, tmp_path, monkeypatch):
    root = tmp_path / "kimi"
    wire = root / "ws_one/unique_session/agents/main/wire.jsonl"
    append(wire, *turn("msg_race", "竞态问题", "正常采集"))
    options = {
        "connector": {"local_kimi": {"backend": "kimi", "settings": {"root": str(root), "start_at": "beginning"}}}
    }
    original_glob = Path.glob

    def glob_without_new_file(self, pattern):
        if self == root:
            return iter(())
        return original_glob(self, pattern)

    monkeypatch.setattr(Path, "glob", glob_without_new_file)
    async with make_app("kimi", components=options) as app:
        assert await poll_kimi(app) == [("msg_race", [[1, 2]])]
        watcher = await app.component("connector", "local_kimi")
        assert watcher.sessions["ws_one/unique_session/agents/main/wire.jsonl"] == "unique_session"


async def test_kimi_cancelled_and_failed_turns_are_not_delivered(make_app, tmp_path):
    wire = tmp_path / "kimi/wm_test/session_status/agents/main/wire.jsonl"
    append(
        wire,
        user("msg_cancelled", "取消的问题"),
        part("取消的半截回答"),
        ended("cancelled"),
        user("msg_failed", "失败的问题"),
        part("失败的半截回答"),
        ended("failed"),
        user("msg_interrupted", "主动中断的问题"),
        part("不会交付"),
        {"type": "turn.cancel", "time": 1798514228000},
        *turn("msg_completed", "正常问题", "正常回答"),
    )
    options = {
        "connector": {
            "local_kimi": {"backend": "kimi", "settings": {"root": str(tmp_path / "kimi"), "start_at": "beginning"}}
        }
    }
    async with make_app("kimi", components=options) as app:
        assert await poll_kimi(app) == [("msg_completed", [[4, 5]])]
        transcript = tmp_path / "workspace/resource/kimi/session_status/messages.jsonl"
        rows = [json.loads(line) for line in transcript.read_text(encoding="utf-8").splitlines()]
        assert [(row["turn_id"], row["role"]) for row in rows if row["role"] == "assistant"] == [
            ("msg_completed", "assistant")
        ]


async def test_kimi_malformed_nested_records_do_not_pause_session(make_app, tmp_path):
    wire = tmp_path / "kimi/wm_test/session_malformed/agents/main/wire.jsonl"
    bad_text = user("msg_bad_text", "placeholder")
    bad_text["message"]["content"] = [{"type": "text", "text": {"unexpected": "object"}}]
    bad_text["message"]["origin"]["clientMetadata"] = 1
    append(
        wire,
        {"type": "context.append_message", "message": []},
        bad_text,
        *turn("msg_valid", "后续正常问题", "后续正常回答"),
    )
    options = {
        "connector": {
            "local_kimi": {"backend": "kimi", "settings": {"root": str(tmp_path / "kimi"), "start_at": "beginning"}}
        }
    }
    async with make_app("kimi", components=options) as app:
        assert await poll_kimi(app) == [("msg_valid", [[1, 2]])]

    watcher = object.__new__(KimiWatcher)
    for record in (
        {"type": "context.append_loop_event", "event": []},
        {"type": "context.append_loop_event", "event": {"type": "content.part", "part": []}},
    ):
        state = {"active": True, "turn_id": "msg", "buf": []}
        assert isinstance(watcher.parse_record(record, state), InvalidRecord)
        assert not state.get("active")


async def test_kimi_extended_message_limit_preserves_details_and_redaction(make_app, tmp_path):
    wire = tmp_path / "kimi/wm_test/session_extended/agents/main/wire.jsonl"
    question = "检查 /storage/work/project 路径。" + "问" * 2100
    answer = "保留命令和版本证据。SECRET_TOKEN=abc-secret-value " + "答" * 1500
    append(wire, *turn("msg_extended", question, answer))
    options = {
        "connector": {
            "local_kimi": {"backend": "kimi", "settings": {"root": str(tmp_path / "kimi"), "start_at": "beginning"}}
        }
    }
    async with make_app("kimi", components=options) as app:
        assert await poll_kimi(app) == [("msg_extended", [[1, 2]])]
        transcript = tmp_path / "workspace/resource/kimi/session_extended/messages.jsonl"
        rows = [json.loads(line) for line in transcript.read_text(encoding="utf-8").splitlines()]
        assert all("omitted_chars" not in row for row in rows)
        assert rows[0]["content"][0]["text"] == question
        assert "答" * 1500 in rows[1]["content"][0]["text"]
        assert "abc-secret-value" not in rows[1]["content"][0]["text"]
