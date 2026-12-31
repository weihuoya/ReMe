"""Optional vector recall over curated notes through an OpenAI-compatible embeddings API."""

import asyncio
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import zipfile
from bisect import bisect_right
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import httpx
import numpy as np
from pydantic import Field, field_validator, model_validator
from reme_app import BaseComponent, BaseStep, FlowError, Ref, Settings, register

from reme.plugins.file_system import CallScope, FileSystem
from reme.core.schema.file_system_error import FileSystemError

from ..documents.markdown import frontmatter


class RecallSettings(Settings):
    source_dirs: list[str] = Field(default_factory=lambda: ["project_dir"], min_length=1)
    base_url: str = "http://127.0.0.1:8082/v1"
    api_key: str = "rocknpu-local"
    model: str = "qwen3"
    chunk_chars: int = Field(default=1400, gt=200, le=8000, strict=True)
    chunk_overlap: int = Field(default=150, ge=0, le=2000, strict=True)
    query_instruction: str = ""
    min_score: float = Field(default=0.0, ge=-1.0, le=1.0)
    exclude_patterns: list[str] = Field(default_factory=list)
    batch_size: int = Field(default=16, gt=0, le=256, strict=True)
    max_files: int = Field(default=5000, gt=0, strict=True)
    max_file_bytes: int = Field(default=8 * 1024 * 1024, gt=0, strict=True)
    read_batch_files: int = Field(default=32, gt=0, strict=True)
    embed_concurrency: int = Field(default=1, ge=1, le=8, strict=True)
    embed_group_size: int = Field(default=160, gt=0, le=2000, strict=True)
    embed_max_retries: int = Field(default=2, ge=0, le=5, strict=True)
    timeout_seconds: float = Field(default=120.0, gt=0)

    @field_validator("exclude_patterns")
    @classmethod
    def valid_exclude_patterns(cls, value):
        for pattern in value:
            re.compile(pattern)
        return value

    @model_validator(mode="after")
    def validate_chunk_window(self):
        if self.chunk_overlap >= self.chunk_chars:
            raise ValueError("chunk_overlap must be smaller than chunk_chars")
        return self


class RecallRequest(Settings):
    query: str = ""
    limit: int = Field(default=3, gt=0, le=20, strict=True)
    refresh: bool = Field(default=False, strict=True)
    path_prefixes: list[str] = Field(default_factory=list)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chunk_text(text: str, size: int, overlap: int):
    """Pack Markdown sections into target-sized chunks, tracking exact original line numbers."""

    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    raw_lines = text.splitlines(keepends=True)
    line_starts = [0]
    for ln in raw_lines:
        line_starts.append(line_starts[-1] + len(ln))

    def line_of(offset: int) -> int:
        return bisect_right(line_starts, offset)

    heading_re = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
    blocks: list[tuple[int, int, str]] = []
    block_char = 0

    def add_block(end_char: int):
        raw_seg = text[block_char:end_char]
        seg = raw_seg.strip()
        if not seg:
            return
        lead = len(raw_seg) - len(raw_seg.lstrip())
        stripped_len = len(raw_seg.rstrip())
        first_char = block_char + lead
        last_char = block_char + stripped_len - 1
        blocks.append((first_char, last_char, seg))

    for pos, raw in enumerate(raw_lines):
        if heading_re.match(raw.rstrip("\r\n")) and pos > 0:
            add_block(line_starts[pos])
            block_char = line_starts[pos]
    add_block(len(text))

    chunks: list[list[tuple[int, int, str]]] = []
    pack: list[tuple[int, int, str]] = []
    pack_chars = 0

    def flush():
        nonlocal pack, pack_chars
        if pack:
            chunks.append(pack)
            pack = []
            pack_chars = 0

    for b_first, b_last, body in blocks:
        if pack and pack_chars + len(body) + 2 > size:
            flush()
        if len(body) > size:
            flush()
            step = max(1, size - overlap)
            for start in range(0, len(body), step):
                raw_seg = body[start : start + size]
                seg = raw_seg.strip()
                if seg:
                    lead = len(raw_seg) - len(raw_seg.lstrip())
                    tail_ws = len(raw_seg) - len(raw_seg.rstrip())
                    first_char = b_first + start + lead
                    last_char = b_first + start + len(raw_seg) - tail_ws - 1
                    chunks.append([(line_of(first_char), line_of(max(first_char, last_char)), seg)])
                if start + size >= len(body):
                    break
            continue
        pack.append((line_of(b_first), line_of(b_last), body))
        pack_chars += len(body) + 2
    flush()

    result = []
    for group in chunks:
        body = "\n\n".join(part[2] for part in group).strip()
        if body:
            result.append((group[0][0], group[-1][1], body))
    return result


def _embedding_prefix(text: str, path: str) -> str:
    meta, body = frontmatter(text, path=path)
    title = meta.name.strip()
    if not title:
        heading = re.search(r"^#{1,4}\s+(.+?)\s*$", body, re.MULTILINE)
        title = heading.group(1).strip() if heading else ""
    if not title:
        title = path.rsplit("/", 1)[-1].removesuffix(".md")
    lines = [f"Title: {title[:200]}"]
    if description := meta.description.strip():
        lines.append(f"Description: {description[:500]}")
    raw_tags = (meta.model_extra or {}).get("memory_tags")
    tags = (
        [tag.strip()[:100] for tag in raw_tags if isinstance(tag, str) and tag.strip()]
        if isinstance(raw_tags, list)
        else []
    )
    if tags:
        lines.append("Tags: " + ", ".join(tags[:20]))
    return "\n".join(lines) + "\n\n"


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


_TEXT_FILE = re.compile(r"texts-[0-9a-f]{64}\.bin")


class _Chunk(NamedTuple):
    uri: str
    ls: int
    le: int
    h: str
    eh: str
    embedded: str | None
    source: tuple[str, object]


@register("recall")
class RecallComponent(BaseComponent):
    component_type = "recall"
    settings_model = RecallSettings
    file_system = Ref(FileSystem)

    _CACHE_VERSION = 3
    _READ_BATCH_BYTES = 8 * 1024 * 1024

    def _init(self):
        self._lock = asyncio.Lock()
        self._rows: list[dict] = []
        self._matrix = np.zeros((0, 1), dtype=np.float32)
        self._client: httpx.AsyncClient | None = None
        self._vec_map: dict = {}
        self._file_meta: dict[str, dict] = {}
        self._dir: Path | None = None
        self._fingerprint = ""
        self._text_file: str | None = None
        self._text_offsets: np.ndarray | None = None
        self._save_lock = threading.Lock()
        self._save_version = 0
        self._exclude = tuple(re.compile(pattern) for pattern in self.settings.exclude_patterns)
        self._refreshing = False
        self._refresh_done = 0
        self._refresh_total = 0
        self._last_refresh_at: str | None = None
        self._last_refresh_seconds: float | None = None
        self._last_error: str | None = None

    async def _start(self):
        index_dir = self.file_system.workspace_dirs.index_dir
        base_recall_dir = self.paths.workspace / index_dir / "recall"
        self._dir = base_recall_dir / self.name
        self._dir.mkdir(parents=True, exist_ok=True)
        legacy_file = base_recall_dir / "index.npz"
        new_file = self._dir / "index.npz"
        if legacy_file.is_file():
            try:
                if new_file.exists():
                    legacy_file.unlink()
                else:
                    os.replace(legacy_file, new_file)
            except OSError:
                self.logger.warning("recall legacy cache migration skipped")
        legacy = self.paths.state_root / "state" / self.paths.instance / "recall"
        if legacy != self._dir and legacy.exists():
            shutil.rmtree(legacy, ignore_errors=True)
        s = self.settings
        self._fingerprint = json.dumps(
            [
                self._CACHE_VERSION,
                s.base_url.rstrip("/"),
                s.model,
                s.chunk_chars,
                s.chunk_overlap,
                sorted(s.source_dirs),
            ],
            ensure_ascii=False,
        )
        self._client = httpx.AsyncClient(
            base_url=s.base_url.rstrip("/"),
            headers={"Authorization": "Bearer " + s.api_key} if s.api_key else {},
            timeout=s.timeout_seconds,
        )
        self._load_cache()
        self._cleanup_text_files()

    async def _close(self):
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _text_path(self, filename=None):
        filename = self._text_file if filename is None else filename
        if filename is None or self._dir is None:
            return None
        return self._dir / filename

    def _texts_for(self, indexes):
        texts = ["" for _ in indexes]
        pending = []
        for position, index in enumerate(indexes):
            row = self._rows[int(index)]
            text = row.get("text")
            if isinstance(text, str):
                texts[position] = text
            else:
                pending.append((position, int(index)))
        if not pending:
            return texts
        path = self._text_path()
        offsets = self._text_offsets
        if path is None or offsets is None:
            self.logger.warning("recall text cache is unavailable")
            return texts
        try:
            with path.open("rb") as handle:
                for position, index in pending:
                    if index < 0 or index + 1 >= len(offsets):
                        raise IndexError(index)
                    start, end = int(offsets[index]), int(offsets[index + 1])
                    handle.seek(start)
                    raw = handle.read(end - start)
                    if len(raw) != end - start:
                        raise EOFError(index)
                    texts[position] = raw.decode("utf-8")
        except (OSError, ValueError, IndexError, EOFError) as exc:
            self.logger.warning(f"recall text cache read failed: {type(exc).__name__}")
        return texts

    def _row_text(self, index):
        return self._texts_for([index])[0]

    def _row_source(self, index):
        row = self._rows[index]
        text = row.get("text")
        if isinstance(text, str):
            return ("new", text)
        return ("old", index)

    def _write_text_file(self, sources, base_file=None, base_offsets=None):
        base_path = self._text_path(base_file)
        base = None
        fd, tmp_name = tempfile.mkstemp(dir=self._dir, prefix=".text-", suffix=".tmp")
        tmp_path = Path(tmp_name)
        offsets = [0]
        digest = hashlib.sha256()
        try:
            try:
                if base_path is not None:
                    base = base_path.open("rb")
                with os.fdopen(fd, "wb") as out:
                    fd = -1
                    for kind, value in sources:
                        if kind == "old":
                            if base is None or base_offsets is None:
                                raise OSError("missing base text cache")
                            index = int(value)
                            start, end = int(base_offsets[index]), int(base_offsets[index + 1])
                            base.seek(start)
                            raw = base.read(end - start)
                            if len(raw) != end - start:
                                raise OSError("truncated base text cache")
                        elif kind == "new":
                            raw = str(value).encode("utf-8")
                        else:
                            raise ValueError("invalid recall text source")
                        out.write(raw)
                        digest.update(raw)
                        offsets.append(offsets[-1] + len(raw))
                    out.flush()
                    os.fsync(out.fileno())
                name = f"texts-{digest.hexdigest()}.bin"
                with self._save_lock:
                    os.replace(tmp_path, self._dir / name)
            finally:
                if base is not None:
                    base.close()
        finally:
            if fd >= 0:
                os.close(fd)
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
        return name, np.asarray(offsets, dtype=np.int64)

    def _cleanup_text_files(self):
        if self._dir is None:
            return
        keep = {self._text_file}
        try:
            with np.load(self._dir / "index.npz", allow_pickle=False) as data:
                meta = json.loads(data["meta"].tobytes().decode("utf-8"))
            if isinstance(meta, dict) and isinstance(meta.get("texts"), dict):
                persisted = meta["texts"].get("file")
                if isinstance(persisted, str) and _TEXT_FILE.fullmatch(persisted):
                    keep.add(persisted)
        except (OSError, ValueError, KeyError, TypeError, UnicodeDecodeError, zipfile.BadZipFile):
            pass
        try:
            for path in self._dir.iterdir():
                if path.is_file() and _TEXT_FILE.fullmatch(path.name) and path.name not in keep:
                    path.unlink(missing_ok=True)
        except OSError as exc:
            self.logger.warning(f"recall text cache cleanup failed: {type(exc).__name__}")

    def _load_cache(self):
        cache_path = self._dir / "index.npz"
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                matrix = data["vectors"]
                meta = json.loads(data["meta"].tobytes().decode("utf-8"))
            if not isinstance(meta, dict) or meta.get("fingerprint") != self._fingerprint:
                return
            rows = meta.get("rows")
            if not isinstance(rows, list) or not all(
                isinstance(row, dict)
                and isinstance(row.get("path"), str)
                and isinstance(row.get("h"), str)
                and isinstance(row.get("eh"), str)
                and len(row["eh"]) == 64
                and isinstance(row.get("ls"), int)
                and isinstance(row.get("le"), int)
                and row.get("ls", 0) >= 1
                and row.get("le", 0) >= row.get("ls", 1)
                for row in rows
            ):
                return
            if matrix.ndim != 2 or matrix.shape[0] != len(rows):
                return
            text_file = None
            text_offsets = None
            compact_rows = rows
            texts_meta = meta.get("texts")
            if texts_meta is None:
                if not all(isinstance(row.get("text"), str) and row["h"] == _digest(row["text"]) for row in rows):
                    return
                if rows:
                    sources = [("new", row["text"]) for row in rows]
                    try:
                        text_file, text_offsets = self._write_text_file(sources)
                    except (OSError, ValueError) as exc:
                        self.logger.warning(f"recall text cache migration deferred: {type(exc).__name__}")
                    else:
                        compact_rows = [
                            {"path": row["path"], "ls": row["ls"], "le": row["le"], "h": row["h"], "eh": row["eh"]}
                            for row in rows
                        ]
            else:
                if not isinstance(texts_meta, dict):
                    return
                text_file = texts_meta.get("file")
                raw_offsets = texts_meta.get("offsets")
                if not isinstance(text_file, str) or not _TEXT_FILE.fullmatch(text_file):
                    return
                if not isinstance(raw_offsets, list) or len(raw_offsets) != len(rows) + 1:
                    return
                if not all(type(value) is int and value >= 0 for value in raw_offsets):
                    return
                if any(end < start for start, end in zip(raw_offsets, raw_offsets[1:])):
                    return
                path = self._dir / text_file
                if path.stat().st_size != raw_offsets[-1]:
                    return
                try:
                    with path.open("rb") as handle:
                        for row, start, end in zip(rows, raw_offsets, raw_offsets[1:]):
                            handle.seek(start)
                            raw = handle.read(end - start)
                            if len(raw) != end - start:
                                return
                            text = raw.decode("utf-8")
                            if row["h"] != _digest(text):
                                return
                except (OSError, UnicodeDecodeError):
                    return
                text_offsets = np.asarray(raw_offsets, dtype=np.int64)
            row_counts: dict[str, int] = {}
            for row in compact_rows:
                row_counts[row["path"]] = row_counts.get(row["path"], 0) + 1
            files_meta = meta.get("files")
            clean_meta = {}
            if isinstance(files_meta, dict):
                for uri, entry in files_meta.items():
                    if (
                        isinstance(uri, str)
                        and isinstance(entry, dict)
                        and isinstance(entry.get("size"), int)
                        and type(entry.get("chunks")) is int
                        and entry["chunks"] == row_counts.get(uri, 0)
                    ):
                        token = entry.get("token")
                        if token is None or isinstance(token, str):
                            clean_meta[uri] = {"token": token, "size": entry["size"], "chunks": entry["chunks"]}
            self._rows = compact_rows
            self._matrix = np.asarray(matrix, dtype=np.float32)
            self._file_meta = clean_meta
            if text_offsets is None and compact_rows:
                text_file = None
            self._text_file = text_file
            self._text_offsets = text_offsets
            if texts_meta is None and compact_rows is not rows:
                try:
                    self._save_cache()
                except (OSError, ValueError) as exc:
                    self.logger.warning(f"recall compact cache migration skipped: {type(exc).__name__}")
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            UnicodeDecodeError,
            zipfile.BadZipFile,
            EOFError,
        ):
            return

    def _save_cache(self, rows=None, matrix=None, file_meta=None, version=None, text_sources=None, base_text=None):
        rows = self._rows if rows is None else rows
        matrix = self._matrix if matrix is None else matrix
        file_meta = self._file_meta if file_meta is None else file_meta
        version = self._save_version if version is None else version
        cache_path = self._dir / "index.npz"
        legacy = any("text" in row for row in rows)
        text_file = None
        text_offsets = None
        if legacy:
            payload = json.dumps(
                {"fingerprint": self._fingerprint, "rows": rows, "files": file_meta}, ensure_ascii=False
            ).encode("utf-8")
        else:
            if text_sources is not None:
                base_file, base_offsets = base_text if base_text is not None else (None, None)
                text_file, text_offsets = self._write_text_file(text_sources, base_file, base_offsets)
            else:
                text_file, text_offsets = self._text_file, self._text_offsets
                if text_file is None or text_offsets is None or len(text_offsets) != len(rows) + 1:
                    if rows:
                        raise ValueError("recall text cache is unavailable")
                    text_file, text_offsets = self._write_text_file([])
            payload = json.dumps(
                {
                    "fingerprint": self._fingerprint,
                    "rows": rows,
                    "files": file_meta,
                    "texts": {"file": text_file, "offsets": [int(value) for value in text_offsets]},
                },
                ensure_ascii=False,
            ).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(dir=self._dir, prefix=".index-", suffix=".tmp")
        tmp_path = Path(tmp_name)
        installed = False
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez(handle, vectors=matrix, meta=np.frombuffer(payload, dtype=np.uint8))
                handle.flush()
                os.fsync(handle.fileno())
            with self._save_lock:
                if version == self._save_version:
                    os.replace(tmp_path, cache_path)
                    installed = True
        finally:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
        if not legacy and installed:
            return text_file, text_offsets
        return None

    async def _embed_batch(self, batch: list[str]) -> np.ndarray:
        retries = self.settings.embed_max_retries
        for attempt in range(retries + 1):
            try:
                resp = await self._client.post("/embeddings", json={"model": self.settings.model, "input": batch})
                resp.raise_for_status()
                payload = resp.json()
                data = payload.get("data") if isinstance(payload, dict) else None
                if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
                    raise ValueError("invalid embeddings payload")
                if len(data) != len(batch) or any(type(item.get("index")) is not int for item in data):
                    raise ValueError("embeddings count or index mismatch")
                data = sorted(data, key=lambda item: item["index"])
                if [item["index"] for item in data] != list(range(len(batch))):
                    raise ValueError("embeddings index mismatch")
                vectors = [item["embedding"] for item in data]
                dim = None
                for vec in vectors:
                    if not isinstance(vec, list) or not vec:
                        raise ValueError("invalid embedding vector")
                    if dim is None:
                        dim = len(vec)
                    elif len(vec) != dim:
                        raise ValueError("inconsistent embedding dimension")
                return _normalize(np.asarray(vectors, dtype=np.float32))
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code if exc.response is not None else 0
                if (status < 500 and status not in (408, 429)) or attempt >= retries:
                    raise FlowError("embedding_unavailable", f"embeddings HTTP {status}") from exc
            except httpx.TransportError as exc:
                if attempt >= retries:
                    raise FlowError(
                        "embedding_unavailable", f"embeddings transport error: {type(exc).__name__}"
                    ) from exc
            except httpx.HTTPError as exc:
                raise FlowError("embedding_unavailable", f"embeddings request failed: {type(exc).__name__}") from exc
            except (KeyError, ValueError, TypeError) as exc:
                raise FlowError("embedding_unavailable", f"embeddings response invalid: {type(exc).__name__}") from exc
            await asyncio.sleep(min(8.0, 0.5 * (2**attempt)))
        raise FlowError("embedding_unavailable", "embeddings request failed after retries")

    @staticmethod
    def _concat_vectors(parts: list[np.ndarray]) -> np.ndarray:
        if any(part.ndim != 2 for part in parts):
            raise FlowError("embedding_dim_mismatch", "embedding batches returned invalid matrix shapes")
        if any(part.shape[1] != parts[0].shape[1] for part in parts):
            raise FlowError("embedding_dim_mismatch", "embedding batches returned inconsistent dimensions")
        try:
            return np.vstack(parts)
        except ValueError as exc:
            raise FlowError("embedding_dim_mismatch", "embedding batches could not be concatenated") from exc

    async def _embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        parts = []
        for start in range(0, len(texts), self.settings.batch_size):
            batch = texts[start : start + self.settings.batch_size]
            parts.append(await self._embed_batch(batch))
        return self._concat_vectors(parts)

    async def _embed_group(self, texts: list[str]) -> np.ndarray:
        concurrency = self.settings.embed_concurrency
        batch_size = self.settings.batch_size
        if concurrency <= 1 or len(texts) <= batch_size:
            return await self._embed(texts)
        sem = asyncio.Semaphore(concurrency)

        async def run_slice(chunk):
            async with sem:
                return await self._embed(chunk)

        slices = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
        tasks = [asyncio.create_task(run_slice(s)) for s in slices]
        try:
            parts = await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return self._concat_vectors(parts)

    async def _scan_chunks(
        self,
    ) -> tuple[list[_Chunk], set[str], dict[str, dict]]:
        roots = [self.file_system.workspace_dirs.workspace_path(d) for d in self.settings.source_dirs]
        scope = CallScope(read_paths=list(roots))
        by_uri: dict[str, tuple[str, object, int, str | None]] = {}
        skipped_large = 0
        try:
            for root in roots:
                async with self.file_system.files(scope=scope) as files:
                    async for info in files.walk(root, hidden=False):
                        if info.kind != "file" or not str(info.path).endswith(".md"):
                            continue
                        uri = str(info.path)
                        if uri in by_uri:
                            continue
                        if any(pattern.search(uri) for pattern in self._exclude):
                            continue
                        if info.size > self.settings.max_file_bytes:
                            skipped_large += 1
                            continue
                        by_uri[uri] = (uri, info.path, info.size or 0, info.change_token)
        except FileSystemError as exc:
            raise FlowError("scan_failed", f"recall walk failed: {exc.code}") from exc
        if skipped_large:
            self.logger.warning(
                f"recall skipped {skipped_large} files exceeding max_file_bytes ({self.settings.max_file_bytes})"
            )
        candidates = sorted(by_uri.values(), key=lambda item: item[0])
        if len(candidates) > self.settings.max_files:
            raise FlowError("limit_exceeded", f"recall source exceeds max_files ({self.settings.max_files})")

        all_tokens = {uri: {"token": token, "size": size} for uri, _path, size, token in candidates}
        old_by_uri: dict[str, list[tuple[int, int, str, str, int]]] = {}
        for index, row in enumerate(self._rows):
            old_by_uri.setdefault(row["path"], []).append((row["ls"], row["le"], row["h"], row["eh"], index))

        items: list[_Chunk] = []
        to_read: list[tuple[str, object, int]] = []
        for uri, path, size, token in candidates:
            cached = self._file_meta.get(uri)
            old_rows = old_by_uri.get(uri, [])
            if (
                token is not None
                and cached is not None
                and cached.get("token") == token
                and cached.get("size") == size
                and cached.get("chunks") == len(old_rows)
            ):
                for ls, le, h, eh, old_index in old_rows:
                    items.append(_Chunk(uri, ls, le, h, eh, None, self._row_source(old_index)))
            else:
                to_read.append((uri, path, size))

        # Sessions share one read budget (default 32MB) and 30s timeout; bound by bytes and file count.
        limits = getattr(self.file_system, "limits", None)
        fs_budget = getattr(limits, "max_total_read_bytes", 32 * 1024 * 1024)
        max_batch_bytes = min(self._READ_BATCH_BYTES, max(1024 * 1024, fs_budget // 4))
        batches: list[list[tuple[str, object, int]]] = []
        batch: list[tuple[str, object, int]] = []
        batch_bytes = 0
        for item in to_read:
            size = item[2]
            if batch and (len(batch) >= self.settings.read_batch_files or batch_bytes + size > max_batch_bytes):
                batches.append(batch)
                batch, batch_bytes = [], 0
            batch.append(item)
            batch_bytes += size
        if batch:
            batches.append(batch)

        failed_uris: set[str] = set()
        for group in batches:
            async with self.file_system.files(scope=scope) as files:
                for uri, path, _size in group:
                    try:
                        raw = b"".join([chunk async for chunk in files.read_bytes(path)])
                    except (FileSystemError, OSError) as exc:
                        self.logger.warning(
                            f"recall skipped unreadable file {uri}: {getattr(exc, 'code', type(exc).__name__)}"
                        )
                        failed_uris.add(uri)
                        continue
                    text = raw.decode("utf-8", errors="replace")
                    prefix = _embedding_prefix(text, uri)
                    for ls, le, body in _chunk_text(text, self.settings.chunk_chars, self.settings.chunk_overlap):
                        embedded = prefix + body
                        items.append(_Chunk(uri, ls, le, _digest(body), _digest(embedded), embedded, ("new", body)))
        items.sort(key=lambda item: (item.uri, item.ls))
        return items, failed_uris, all_tokens

    def _state_signature(self, rows=None, file_meta=None) -> tuple:
        rows = self._rows if rows is None else rows
        file_meta = self._file_meta if file_meta is None else file_meta
        rows_sig = tuple((r["path"], r["ls"], r["le"], r["h"], r["eh"]) for r in rows)
        meta_sig = tuple(sorted((k, v.get("token"), v.get("size"), v.get("chunks")) for k, v in file_meta.items()))
        return rows_sig, meta_sig

    def _assemble(self, desired_h):
        rows = []
        vectors = []
        sources = []
        for item in desired_h:
            vec = self._vec_map.get(item.eh)
            if vec is not None:
                rows.append({"path": item.uri, "ls": item.ls, "le": item.le, "h": item.h, "eh": item.eh})
                vectors.append(vec)
                sources.append(item.source)
        return rows, (np.vstack(vectors) if vectors else np.zeros((0, 1), dtype=np.float32)), sources

    def _sync_file_meta(self, all_tokens, desired_h, failed_uris, available_eh):
        uri_hashes: dict[str, set] = {}
        uri_counts: dict[str, int] = {}
        for item in desired_h:
            uri_hashes.setdefault(item.uri, set()).add(item.eh)
            uri_counts[item.uri] = uri_counts.get(item.uri, 0) + 1
        meta = {}
        for uri, entry in all_tokens.items():
            if uri in failed_uris:
                continue
            if all(eh in available_eh for eh in uri_hashes.get(uri, ())):
                meta[uri] = {**entry, "chunks": uri_counts.get(uri, 0)}
        return meta

    async def refresh(self) -> int:
        async with self._lock:
            snapshot = (
                self._rows,
                self._matrix,
                self._file_meta,
                self._vec_map,
                self._text_file,
                self._text_offsets,
            )
            started = time.monotonic()
            self._refreshing = True
            self._refresh_done = 0
            self._refresh_total = 0
            self._last_error = None
            try:
                count = await self._refresh_locked()
                self._last_refresh_at = datetime.now().astimezone().isoformat(timespec="seconds")
                self._last_refresh_seconds = round(time.monotonic() - started, 3)
                return count
            except BaseException as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"[:300]
                (
                    self._rows,
                    self._matrix,
                    self._file_meta,
                    self._vec_map,
                    self._text_file,
                    self._text_offsets,
                ) = snapshot
                raise
            finally:
                self._refreshing = False
                self._cleanup_text_files()

    def status(self) -> dict:
        cache_updated_at = None
        if self._dir is not None:
            try:
                cache_updated_at = (
                    datetime.fromtimestamp((self._dir / "index.npz").stat().st_mtime)
                    .astimezone()
                    .isoformat(timespec="seconds")
                )
            except OSError:
                pass
        rows = self._rows
        return {
            "available": True,
            "model": self.settings.model,
            "base_url": self.settings.base_url,
            "source_dirs": list(self.settings.source_dirs),
            "min_score": self.settings.min_score,
            "chunk_chars": self.settings.chunk_chars,
            "indexed_chunks": len(rows),
            "indexed_files": len({row["path"] for row in rows}),
            "dimension": int(self._matrix.shape[1]) if self._matrix.ndim == 2 and self._matrix.shape[0] else None,
            "refreshing": self._refreshing,
            "progress": {"done": self._refresh_done, "total": self._refresh_total} if self._refreshing else None,
            "last_refresh_at": self._last_refresh_at,
            "last_refresh_seconds": self._last_refresh_seconds,
            "last_error": self._last_error,
            "cache_updated_at": cache_updated_at,
        }

    async def _refresh_locked(self) -> int:
        base_text = (self._text_file, self._text_offsets)
        desired, failed_uris, all_tokens = await self._scan_chunks()
        if failed_uris and self._rows:
            present = {item.uri for item in desired}
            keep = [
                _Chunk(r["path"], r["ls"], r["le"], r["h"], r["eh"], None, self._row_source(index))
                for index, r in enumerate(self._rows)
                if r["path"] in failed_uris and r["path"] not in present
            ]
            if keep:
                desired = sorted(desired + keep, key=lambda item: (item.uri, item.ls))

        existing_eh = {row["eh"] for row in self._rows}
        pending = []
        seen_pending = set()
        for item in desired:
            if item.eh not in existing_eh and item.eh not in seen_pending:
                seen_pending.add(item.eh)
                if item.embedded is not None:
                    text = item.embedded
                elif item.source[0] == "new":
                    text = str(item.source[1])
                else:
                    text = self._row_text(int(item.source[1]))
                pending.append((item.eh, text))

        unchanged_rows = len(desired) == len(self._rows) and all(
            row["path"] == item.uri
            and row["ls"] == item.ls
            and row["le"] == item.le
            and row["h"] == item.h
            and row["eh"] == item.eh
            for row, item in zip(self._rows, desired)
        )
        self._refresh_total = len(desired)
        if not pending and unchanged_rows:
            old_meta = self._file_meta
            meta = self._sync_file_meta(all_tokens, desired, failed_uris, existing_eh)
            self._refresh_done = self._refresh_total
            self._file_meta = meta
            if meta != old_meta:
                self._save_version += 1
                saved = await asyncio.to_thread(self._save_cache, self._rows, self._matrix, meta, self._save_version)
                if saved is not None:
                    self._text_file, self._text_offsets = saved
            self._vec_map = {}
            return len(self._rows)

        self._vec_map = {}
        for idx, row in enumerate(self._rows):
            self._vec_map.setdefault(row["eh"], self._matrix[idx])
        self._refresh_done = sum(1 for item in desired if item.eh in self._vec_map)
        last_saved_sig = self._state_signature()
        group_size = self.settings.embed_group_size
        for start in range(0, len(pending), group_size):
            end = start + group_size
            computed = await self._embed_group([text for _, text in pending[start:end]])
            for (h, _body), vec in zip(pending[start:end], computed):
                if self._matrix.shape[0] > 0 and vec.shape[0] != self._matrix.shape[1]:
                    raise FlowError("embedding_dim_mismatch", "new embedding dimension differs from cached index")
                self._vec_map[h] = vec
            rows, matrix, text_sources = self._assemble(desired)
            meta = self._sync_file_meta(all_tokens, desired, failed_uris, self._vec_map)
            self._refresh_done = sum(1 for item in desired if item.eh in self._vec_map)
            sig = self._state_signature(rows, meta)
            saved = None
            if sig != last_saved_sig:
                self._save_version += 1
                saved = await asyncio.to_thread(
                    self._save_cache, rows, matrix, meta, self._save_version, text_sources, base_text
                )
                if saved is None:
                    raise FileSystemError("file_conflict", "recall cache save was superseded")
                last_saved_sig = sig
            self._rows, self._matrix, self._file_meta = rows, matrix, meta
            if saved is not None:
                self._text_file, self._text_offsets = saved

        rows, matrix, text_sources = self._assemble(desired)
        meta = self._sync_file_meta(all_tokens, desired, failed_uris, self._vec_map)
        self._refresh_done = sum(1 for item in desired if item.eh in self._vec_map)
        sig = self._state_signature(rows, meta)
        saved = None
        if sig != last_saved_sig:
            self._save_version += 1
            saved = await asyncio.to_thread(
                self._save_cache, rows, matrix, meta, self._save_version, text_sources, base_text
            )
            if saved is None:
                raise FileSystemError("file_conflict", "recall cache save was superseded")
        self._rows, self._matrix, self._file_meta = rows, matrix, meta
        if saved is not None:
            self._text_file, self._text_offsets = saved
        self._vec_map = {}
        return len(self._rows)

    async def search(
        self, query: str, limit: int, refresh: bool, path_prefixes: list[str] | None = None
    ) -> tuple[str, list[dict]]:
        q = query.strip()
        if not q:
            count = await self.refresh()
            return f"recall index refreshed: {count} chunks", []
        if refresh:
            try:
                await self.refresh()
            except (FlowError, FileSystemError, OSError) as exc:
                if getattr(exc, "code", None) == "embedding_dim_mismatch":
                    raise
                if self._matrix.shape[0] == 0:
                    raise
                # When refresh fails, still serve from the existing in-memory index.
                self.logger.warning(
                    f"recall refresh skipped, querying existing index: {getattr(exc, 'code', type(exc).__name__)}"
                )
        if self._matrix.shape[0] == 0:
            return "", []
        instruction = self.settings.query_instruction
        if instruction and not instruction.endswith((" ", "\n", "\t")):
            instruction += " "
        qvec = (await self._embed([instruction + q]))[0]
        if self._matrix.shape[1] != qvec.shape[0]:
            raise FlowError(
                "embedding_dim_mismatch",
                f"query vector dim {qvec.shape[0]} != index dim {self._matrix.shape[1]}; check model or reset cache",
            )
        scores = self._matrix @ qvec
        prefixes = tuple(
            p if p.startswith("remefs://") else "remefs://" + p.lstrip("/")
            for p in (path_prefixes or [])
            if isinstance(p, str) and p.strip()
        )
        if prefixes:
            mask = np.fromiter(
                (row["path"].startswith(prefixes) for row in self._rows), dtype=bool, count=len(self._rows)
            )
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)
        selected = []
        seen_files = set()
        for idx in order:
            idx = int(idx)
            score = float(scores[idx])
            if score < self.settings.min_score:
                break
            row = self._rows[idx]
            if row["path"] in seen_files:
                continue
            seen_files.add(row["path"])
            selected.append((idx, row, score))
            if len(selected) >= limit:
                break
        if not selected:
            return "", []
        snippets = self._texts_for([item[0] for item in selected])
        chosen = []
        results = []
        for (idx, row, score), text in zip(selected, snippets):
            results.append(
                {
                    "path": row["path"],
                    "score": round(score, 4),
                    "line_start": row["ls"],
                    "line_end": row["le"],
                    "snippet": text,
                }
            )
            chosen.append(f"{row['path']}\n[lines {row['ls']}-{row['le']}, score={score:.3f}]\n{text}")
        return "\n\n".join(chosen), results


@register("recall_step")
class RecallStep(BaseStep):
    input_model = RecallRequest
    recall = Ref(RecallComponent)

    async def execute(self, ctx):
        answer, results = await self.recall.search(
            ctx.request.query, ctx.request.limit, ctx.request.refresh, ctx.request.path_prefixes
        )
        ctx.metadata["results"] = results
        return answer
