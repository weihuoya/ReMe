"""List workspace Markdown documents by directory for the dashboard tree."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from reme_app import FlowError, Settings, register
from reme.core import BaseStep
from reme.plugins.file_system.documents.markdown import frontmatter

_DOC_ROOTS = ("global", "session", "project", "plugin")


class DocumentsRequest(Settings):
    path: str = ""


def _uri(root: Path, target: Path) -> str:
    relative = target.relative_to(root).as_posix()
    return "remefs://" + ("" if relative == "." else relative)


def _file_meta(path: Path, name: str) -> dict:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    meta, body = frontmatter(text, path=str(path))
    data = {}
    if description := meta.description.strip():
        data["description"] = description[:300]
    raw_tags = (meta.model_extra or {}).get("memory_tags")
    if isinstance(raw_tags, list):
        tags = [tag.strip()[:40] for tag in raw_tags if isinstance(tag, str) and tag.strip()]
        if tags:
            data["tags"] = tags[:8]
    if name == "SUMMARY.md":
        lines = [line.strip() for line in body.splitlines() if line.strip() and not line.strip().startswith("#")]
        if lines:
            data["summary"] = " ".join(lines)[:160]
    return data


def _entry(root: Path, entry: os.DirEntry) -> dict | None:
    try:
        if entry.is_symlink():
            return None
        is_dir = entry.is_dir(follow_symlinks=False)
        if not is_dir and not entry.name.endswith(".md"):
            return None
        info = entry.stat(follow_symlinks=False)
    except OSError:
        return None
    path = Path(entry.path)
    item = {
        "name": entry.name,
        "path": _uri(root, path),
        "kind": "directory" if is_dir else "file",
        "size": info.st_size,
        "updated_at": datetime.fromtimestamp(info.st_mtime).astimezone().isoformat(timespec="seconds"),
    }
    if not is_dir:
        item.update(_file_meta(path, entry.name))
    return item


def _list(root: Path, target: Path) -> list[dict]:
    try:
        entries = list(os.scandir(target))
    except OSError:
        return []
    items = [item for entry in entries if not entry.name.startswith(".") for item in [_entry(root, entry)] if item]
    items.sort(
        key=lambda item: (
            item["kind"] != "directory",
            0 if item["name"] == "SUMMARY.md" else 1,
            item["name"].lower(),
        )
    )
    return items


@register("reme_documents_step")
class DocumentsStep(BaseStep):
    input_model = DocumentsRequest

    async def execute(self, ctx):
        root = ctx.paths.workspace.resolve()
        raw = ctx.request.path.strip()
        if not raw or raw == "remefs://":
            items = []
            for name in _DOC_ROOTS:
                target = root / name
                if target.is_dir() and not target.is_symlink():
                    info = target.stat()
                    items.append(
                        {
                            "name": name,
                            "path": _uri(root, target),
                            "kind": "directory",
                            "size": 0,
                            "updated_at": datetime.fromtimestamp(info.st_mtime).astimezone().isoformat(
                                timespec="seconds"
                            ),
                        }
                    )
            try:
                top_files = [
                    item
                    for entry in os.scandir(root)
                    if entry.is_file(follow_symlinks=False)
                    and entry.name.endswith(".md")
                    for item in [_entry(root, entry)]
                    if item
                ]
            except OSError:
                top_files = []
            items.extend(top_files)
            return {"path": "remefs://", "items": items}
        relative = raw[len("remefs://") :] if raw.startswith("remefs://") else raw
        parts = Path(relative).parts
        if not parts or parts[0] not in _DOC_ROOTS or ".." in parts:
            raise FlowError("forbidden", "path is outside workspace document roots")
        target = (root / Path(*parts)).resolve()
        if not target.is_relative_to(root) or not target.is_dir():
            raise FlowError("not_found", "document directory not found")
        return {"path": _uri(root, target), "items": _list(root, target)}
