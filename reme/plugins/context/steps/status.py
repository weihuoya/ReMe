"""Read-only ReMe metrics for local dashboards."""

from __future__ import annotations

import os
import shutil
import stat
import time
from datetime import datetime
from pathlib import Path

from reme_app import register
from reme.core import BaseStep

from ..components.agent.usage import read_usage

_DOC_DIRS = ("session", "global", "project", "plugin")
_STORAGE_DIRS = (
    "global",
    "session",
    "project",
    "plugin",
    "resource",
    "indexes",
    "logs",
    "state",
    "agents",
    "daemon",
    "storage",
)
_CACHE_TTL = 15.0
_CACHE: dict[str, tuple[float, dict]] = {}


def _size(path: Path) -> int:
    try:
        info = path.lstat()
    except OSError:
        return 0
    if stat.S_ISREG(info.st_mode):
        return info.st_size
    if not stat.S_ISDIR(info.st_mode):
        return 0
    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
            except OSError:
                continue
    return total


def _documents(root: Path, today: str) -> dict:
    counts = {name: 0 for name in _DOC_DIRS}
    summaries = 0
    updated_today = 0
    latest = 0.0
    for name in _DOC_DIRS:
        base = root / name
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [item for item in dirnames if not item.startswith(".")]
            for filename in filenames:
                if not filename.endswith(".md"):
                    continue
                try:
                    info = os.stat(Path(dirpath) / filename)
                except OSError:
                    continue
                counts[name] += 1
                if filename == "SUMMARY.md":
                    summaries += 1
                latest = max(latest, info.st_mtime)
                if datetime.fromtimestamp(info.st_mtime).astimezone().date().isoformat() == today:
                    updated_today += 1
    updated_at = (
        datetime.fromtimestamp(latest).astimezone().isoformat(timespec="seconds") if latest else None
    )
    return {
        "total": sum(counts.values()),
        "summaries": summaries,
        **counts,
        "updated_at": updated_at,
        "updated_today": updated_today,
    }


def _storage(root: Path) -> dict:
    result = {"workspace_bytes": _size(root)}
    for name in _STORAGE_DIRS:
        result[f"{name}_bytes"] = _size(root / name)
    try:
        usage = shutil.disk_usage(root)
        result["free_bytes"] = usage.free
        result["disk_total_bytes"] = usage.total
    except OSError:
        result["free_bytes"] = None
        result["disk_total_bytes"] = None
    return result


def _filesystem_metrics(root: Path) -> dict:
    key = str(root)
    now = time.monotonic()
    cached = _CACHE.get(key)
    if cached and now - cached[0] < _CACHE_TTL:
        return cached[1]
    today = datetime.now().astimezone().date().isoformat()
    result = {"documents": _documents(root, today), "storage": _storage(root)}
    _CACHE[key] = (now, result)
    return result


@register("reme_status_step")
class StatusStep(BaseStep):
    async def execute(self, ctx):
        paths = ctx.paths
        metrics = _filesystem_metrics(paths.workspace)
        vector = {"available": False}
        if "default" in ctx.component_names("recall"):
            try:
                vector = (await ctx.component("recall", "default")).status()
            except Exception:
                vector = {"available": False}
        return {
            "usage": read_usage(paths),
            "documents": metrics["documents"],
            "storage": metrics["storage"],
            "vector": vector,
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
