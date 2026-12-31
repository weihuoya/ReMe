"""Persist portable model token usage reported by Context Agents."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime
from pathlib import Path

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_FIELDS = ("calls", "input_tokens", "output_tokens", "total_tokens")


def _empty_bucket() -> dict:
    return {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def _lock(path: Path) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(str(path), threading.Lock())


def usage_path(paths) -> Path:
    return paths.state_root / "state" / paths.instance / "usage.json"


def _normalize_bucket(raw) -> dict:
    bucket = _empty_bucket()
    if isinstance(raw, dict):
        for field in _FIELDS:
            value = raw.get(field)
            if type(value) is int and value >= 0:
                bucket[field] = value
    return bucket


def _normalize(data, today: str) -> dict:
    data = data if isinstance(data, dict) else {}
    raw_today = data.get("today")
    today_bucket = _normalize_bucket(raw_today)
    if not isinstance(raw_today, dict) or raw_today.get("date") != today:
        today_bucket = _empty_bucket()
    result = {
        "version": 1,
        "updated_at": data.get("updated_at") if isinstance(data.get("updated_at"), str) else None,
        "total": _normalize_bucket(data.get("total")),
        "today": {**today_bucket, "date": today},
        "by_agent": {},
    }
    agents = data.get("by_agent")
    if isinstance(agents, dict):
        for name, raw in agents.items():
            if isinstance(name, str) and name:
                result["by_agent"][name] = _normalize_bucket(raw)
    return result


def read_usage(paths, *, now: datetime | None = None) -> dict:
    now = now or datetime.now().astimezone()
    today = now.date().isoformat()
    path = usage_path(paths)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    result = _normalize(data, today)
    result["available"] = isinstance(data, dict)
    return result


def record_usage(paths, agent_name: str, usage) -> dict | None:
    if not isinstance(usage, dict):
        return None
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    if (
        type(input_tokens) is not int
        or type(output_tokens) is not int
        or input_tokens < 0
        or output_tokens < 0
    ):
        return None
    total = input_tokens + output_tokens
    if total <= 0:
        return None
    now = datetime.now().astimezone()
    today = now.date().isoformat()
    path = usage_path(paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock(path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        state = _normalize(data, today)
        for bucket in (
            state["total"],
            state["today"],
            state["by_agent"].setdefault(agent_name, _empty_bucket()),
        ):
            bucket["calls"] += 1
            bucket["input_tokens"] += input_tokens
            bucket["output_tokens"] += output_tokens
            bucket["total_tokens"] += total
        state["updated_at"] = now.isoformat(timespec="seconds")
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".usage-", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(state, handle, ensure_ascii=False, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
        finally:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
        return state
