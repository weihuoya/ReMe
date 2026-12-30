"""Collect visible Kimi Code turns from main-agent wire.jsonl logs without tool payloads."""

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

from reme_app import register

from .base import InvalidRecord, content, message
from .base_jsonl import BaseJsonlWatcher

_INJECTED_RE = re.compile(
    r"<(system-reminder|hook_result|reme-recall|local-command-caveat|local-command-stdout|local-command-stderr)"
    r"[^>]*>.*?</\1>",
    re.DOTALL,
)


def _timestamp(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(value / 1000, tz=timezone.utc).isoformat()
        except (ValueError, OverflowError, OSError):
            return None
    return value if isinstance(value, str) else None


def _text_blocks(raw):
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, list):
        return ""
    texts = [
        part["text"]
        for part in raw
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str) and part["text"]
    ]
    return "\n".join(texts)


def _display_text(msg):
    origin = msg.get("origin") or {}
    metadata = origin.get("clientMetadata")
    for item in metadata if isinstance(metadata, list) else []:
        composer = item.get("kimi_code_composer") if isinstance(item, dict) else None
        if (
            isinstance(composer, dict)
            and isinstance(composer.get("display_text"), str)
            and composer["display_text"].strip()
        ):
            return composer["display_text"].strip()
    return _INJECTED_RE.sub("", _text_blocks(msg.get("content"))).strip()


@register("kimi")
class KimiWatcher(BaseJsonlWatcher):
    pattern = "*/*/agents/main/wire.jsonl"

    def session_id(self, first, fallback):
        return fallback

    def _session_id(self, path, disambiguate=False):
        relative = path.as_posix()
        base_name = path.parents[2].name
        if not disambiguate and self.journal.paths.get(base_name) in (None, relative):
            return base_name
        digest = hashlib.sha1(str(self.root / path.parents[2]).encode("utf-8")).hexdigest()[:8]
        session_id = f"{path.parents[3].name}-{base_name}-{digest}"
        if self.journal.paths.get(session_id) not in (None, relative):
            raise ValueError("Kimi session ID collision")
        return session_id

    def fallback_session_id(self, chunk):
        return self._session_id(chunk.path)

    @staticmethod
    def record_content(record, role):
        # KimiWatcher passes plain content blocks (no deferred `record` parts),
        # so jsonl_replay never materializes deferred entries through here.
        return []

    async def _collect_pages(self, scope, report):
        by_dir_name: dict[str, set] = {}
        paths = list(self.root.glob(self.pattern))
        for path in paths:
            by_dir_name.setdefault(path.parents[2].name, set()).add(path.parents[2])
        for path in paths:
            relative = path.relative_to(self.root).as_posix()
            if relative in self.sessions:
                continue
            base_name = path.parents[2].name
            duplicate = len(by_dir_name.get(base_name, ())) > 1
            self.sessions[relative] = self._session_id(Path(relative), disambiguate=duplicate)
        await super()._collect_pages(scope, report)

    def parse(self, record, state):
        kind = record.get("type")
        if kind == "profile.bind":
            disclosure = record.get("environmentDisclosure")
            if isinstance(disclosure, dict) and isinstance(disclosure.get("cwd"), str):
                state["cwd"] = disclosure["cwd"]
            return None

        when = _timestamp(record.get("time"))

        if kind == "context.append_message":
            msg = record.get("message")
            if not isinstance(msg, dict):
                return InvalidRecord("invalid Kimi message")
            origin = msg.get("origin") or {}
            if msg.get("role") != "user" or not isinstance(origin, dict) or origin.get("kind") != "user":
                return None
            text = _display_text(msg)
            if not text:
                return None
            message_id = msg.get("id")
            turn_id = (
                message_id
                if isinstance(message_id, str) and message_id
                else f"{record.get('time')}:{state.get('sequence', 0)}"
            )
            state["turn_id"] = turn_id
            state["buf"] = []
            return message(state, "user", content([{"type": "text", "text": text}]), when, identity=turn_id)

        if kind == "turn.cancel":
            state["active"] = False
            state["buf"] = []
            return None

        if not state.get("active"):
            return None

        if kind == "context.append_loop_event":
            event = record.get("event")
            if not isinstance(event, dict):
                return InvalidRecord("invalid Kimi loop event")
            part = event.get("part")
            if part is not None and not isinstance(part, dict):
                return InvalidRecord("invalid Kimi content part")
            part = part or {}
            if (
                event.get("type") == "content.part"
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
                and part["text"].strip()
            ):
                state.setdefault("buf", []).append(part["text"].strip())
            return None

        if kind == "turn.ended":
            body = "\n\n".join(state.get("buf", [])).strip()
            state["buf"] = []
            if record.get("reason") not in (None, "completed") or not body:
                state["active"] = False
                return None
            identity = f"{state['turn_id']}:reply"
            parts = content([{"type": "text", "text": body}])
            return message(state, "assistant", parts, when, phase="final_answer", identity=identity)

        return None
