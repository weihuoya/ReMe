"""Vector recall chunking, cache atomicity/validation and refresh behavior."""

import asyncio
import hashlib
import json
import math
import re
import threading

import numpy as np
import pytest
from pydantic import ValidationError
from reme_app import FlowError

from reme.plugins.file_system.components.recall import RecallComponent, RecallRequest, RecallSettings, _chunk_text


def _hash_embed(texts):
    rows = []
    for text in texts:
        vec = np.zeros(256, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower()):
            slot = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "little") % 256
            vec[slot] += 1.0
        norm = math.sqrt(float(vec @ vec)) or 1.0
        rows.append(vec / norm)
    return np.vstack(rows)


def test_markdown_chunks_keep_heading_context():
    text = "# 标题\n\n## 电源约束\n\nSVS 降压规则正文。\n\n## 升级步骤\n\n先停服务再替换二进制。\n"
    chunks = _chunk_text(text, size=500, overlap=50)
    assert all("电源约束" in body or "升级步骤" in body or "标题" in body for _, _, body in chunks)
    joined = "\n".join(body for _, _, body in chunks)
    assert "SVS 降压规则正文" in joined and "先停服务再替换二进制" in joined
    assert chunks[0][0] == 1


def test_long_section_slices_have_exact_line_numbers():
    lines = ["# 长标题", ""] + [f"line {i} token{i}" for i in range(120)]
    text = "\n".join(lines) + "\n"
    chunks = _chunk_text(text, size=300, overlap=40)
    assert len(chunks) > 1
    raw_lines = text.splitlines()
    for ls, le, body in chunks:
        assert 1 <= ls <= le <= len(raw_lines)
        body_lines = [ln for ln in body.splitlines() if ln.strip()]
        assert body_lines[0] in raw_lines[ls - 1], (ls, le, body_lines[0])
        assert body_lines[-1] in raw_lines[le - 1], (ls, le, body_lines[-1])
        for m in re.finditer(r"line (\d+)", body):
            expected_line = int(m.group(1)) + 3
            assert ls <= expected_line <= le, (ls, le, expected_line)


def test_chunk_text_trailing_whitespace_does_not_shift_end_line():
    for sep in ("\n", "\r\n", "  \n", "   "):
        text = "# H\n\n" + ("abc   " + sep) * 3 + "def\n"
        total_lines = len(text.splitlines())
        for ls, le, body in _chunk_text(text, size=12, overlap=2):
            raw_lines = text.splitlines()
            assert 1 <= ls <= le <= total_lines, (sep, ls, le)
            body_lines = [ln for ln in body.splitlines() if ln.strip()]
            assert body_lines[0] in raw_lines[ls - 1]
            assert body_lines[-1] in raw_lines[le - 1]
        chunks = _chunk_text(text, size=12, overlap=2)
        assert chunks[0][0] == 1 and chunks[0][1] == 3, (sep, chunks[0])


def test_chunk_settings_validate_overlap_and_request_default():
    with pytest.raises(ValidationError):
        RecallSettings(chunk_chars=400, chunk_overlap=400)
    with pytest.raises(ValidationError):
        RecallSettings(chunk_chars=300, chunk_overlap=500)
    assert RecallRequest().refresh is False


def _make_app(tmp_path):
    from reme import ReMe

    return ReMe(
        plugins=["file-system"],
        workspace={"root": str(tmp_path)},
        components={"recall": {"default": {"backend": "recall", "settings": {"source_dirs": ["project_dir/digest"]}}}},
        jobs={"recall": {"steps": [{"backend": "recall_step", "refs": {"recall": "default"}}]}},
    )


def _patch_hash_embed(monkeypatch, calls):
    async def fake_embed(self, texts):
        calls.append(list(texts))
        return _hash_embed(texts)

    monkeypatch.setattr(RecallComponent, "_embed", fake_embed)


async def test_recall_incremental_cache_and_distinct_files(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    (tmp_path / "project/digest/alpha.md").write_text(
        "# Alpha 规则\n\nalpha alpha 发布前必须校验哈希。\n", encoding="utf-8"
    )
    (tmp_path / "project/digest/beta.md").write_text("# Beta 记录\n\nbeta beta 网络代理配置。\n", encoding="utf-8")

    calls = []
    _patch_hash_embed(monkeypatch, calls)

    async with _make_app(tmp_path) as app:
        result = await app.call("recall", query="")
        assert result.success and "chunks" in result.answer
        built_count = sum(len(batch) for batch in calls)

        result = await app.call("recall", query="alpha 校验哈希", limit=3, refresh=False)
        assert result.success
        assert result.metadata["results"][0]["path"].endswith("alpha.md")
        assert len({row["path"] for row in result.metadata["results"]}) == len(result.metadata["results"])

        # Default refresh=False does not rescan, and explicit refresh with 0 pending embeds nothing new.
        before = sum(len(batch) for batch in calls)
        await app.call("recall", query="alpha")
        assert sum(len(batch) for batch in calls) == before + 1
        await app.call("recall", query="", refresh=True)
        assert sum(len(batch) for batch in calls) == before + 1
        assert built_count > 0

        comp = await app.component("recall", "default")
        assert (comp._dir / "index.npz").is_file()
        assert not (comp._dir / "vectors.npy").exists()

    async with _make_app(tmp_path) as reopened:
        result = await reopened.call("recall", query="beta 网络代理", limit=2, refresh=False)
        assert result.success
        assert result.metadata["results"][0]["path"].endswith("beta.md")


async def test_recall_cache_corruption_and_fingerprint_change_recover(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    (tmp_path / "project/digest/alpha.md").write_text("# Alpha\n\nalpha 独特词条一。\n", encoding="utf-8")
    calls = []
    _patch_hash_embed(monkeypatch, calls)

    async with _make_app(tmp_path) as app:
        await app.call("recall", query="")
        comp = await app.component("recall", "default")
        cache_path = comp._dir / "index.npz"
        assert cache_path.exists()

    # Truncated/corrupt archive is ignored cleanly and rebuilt.
    raw = cache_path.read_bytes()
    cache_path.write_bytes(raw[: max(16, len(raw) // 2)])
    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        assert len(comp._rows) == 0
        r = await app.call("recall", query="alpha", refresh=True)
        assert r.success and r.metadata["results"][0]["path"].endswith("alpha.md")

    # Mismatched row hashes inside a valid archive are also rejected on load.
    with np.load(cache_path, allow_pickle=False) as data:
        vectors = data["vectors"]
        meta = json.loads(data["meta"].tobytes().decode("utf-8"))
    for row in meta["rows"]:
        row["h"] = "0" * 64
    bad_tmp = cache_path.parent / "bad.npz"
    np.savez(bad_tmp, vectors=vectors, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
    bad_tmp.replace(cache_path)
    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        assert len(comp._rows) == 0

    # Changing fingerprint settings invalidates previous cache cleanly.
    from reme import ReMe

    other = ReMe(
        plugins=["file-system"],
        workspace={"root": str(tmp_path)},
        components={
            "recall": {
                "default": {
                    "backend": "recall",
                    "settings": {"source_dirs": ["project_dir/digest"], "chunk_chars": 1000},
                }
            }
        },
        jobs={"recall": {"steps": [{"backend": "recall_step", "refs": {"recall": "default"}}]}},
    )
    async with other as app:
        comp = await app.component("recall", "default")
        assert len(comp._rows) == 0


async def test_recall_query_instruction_separator_and_refresh_degrade(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    (tmp_path / "project/digest/alpha.md").write_text("# Alpha\n\nalpha 发布前校验。\n", encoding="utf-8")
    calls = []

    async def fake_embed(self, texts):
        calls.append(list(texts))
        return _hash_embed(texts)

    monkeypatch.setattr(RecallComponent, "_embed", fake_embed)
    from reme import ReMe

    def make(instr):
        return ReMe(
            plugins=["file-system"],
            workspace={"root": str(tmp_path)},
            components={
                "recall": {
                    "default": {
                        "backend": "recall",
                        "settings": {"source_dirs": ["project_dir/digest"], "query_instruction": instr},
                    }
                }
            },
            jobs={"recall": {"steps": [{"backend": "recall_step", "refs": {"recall": "default"}}]}},
        )

    async with make("Instruct: retrieve notes\nQuery:") as app:
        await app.call("recall", query="")
        calls.clear()
        await app.call("recall", query="alpha 校验")
        assert calls[0][0].endswith("Query: alpha 校验")

    # When explicit refresh fails on document re-embed, query still serves existing matrix.
    async with make("Instruct: retrieve notes\nQuery:") as app:
        await app.call("recall", query="")
        comp = await app.component("recall", "default")
        original_embed = comp._embed
        attempted = []

        async def failing_docs(self, texts):
            attempted.append(list(texts))
            if any("强制更新校验" in t and "Query:" not in t for t in texts):
                raise FlowError("embedding_unavailable", "simulated outage")
            return await original_embed(texts)

        (tmp_path / "project/digest/alpha.md").write_text(
            "# Alpha\n\nalpha 发布前必须强制更新校验。\n", encoding="utf-8"
        )
        monkeypatch.setattr(RecallComponent, "_embed", failing_docs)
        r = await app.call("recall", query="alpha 校验", refresh=True)
        assert r.success and r.metadata["results"][0]["path"].endswith("alpha.md")
        assert attempted and any("强制更新校验" in t for batch in attempted for t in batch)
        assert "强制更新校验" not in r.answer and "发布前校验" in r.answer


async def test_recall_dedup_embed_and_skip_unchanged_save(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    shared = "# 共同段落\n\n完全相同的一段内容用于去重校验。\n"
    (tmp_path / "project/digest/a.md").write_text(shared, encoding="utf-8")
    (tmp_path / "project/digest/b.md").write_text(shared, encoding="utf-8")
    calls = []
    _patch_hash_embed(monkeypatch, calls)

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        cache_path = comp._dir / "index.npz"
        assert not cache_path.exists()
        await app.call("recall", query="")
        embedded_texts = [t for batch in calls for t in batch]
        assert len(embedded_texts) == len(set(embedded_texts)), "duplicate bodies embedded more than once"
        assert len(comp._rows) == 2, "identical chunks from two files must both stay in rows"

        inode = cache_path.stat().st_ino
        mtime = cache_path.stat().st_mtime_ns
        await app.call("recall", query="")
        await app.call("recall", query="共同段落", refresh=True)
        st = cache_path.stat()
        assert st.st_ino == inode and st.st_mtime_ns == mtime


async def test_recall_read_failure_preserves_rows_and_byte_batching(tmp_path, monkeypatch):
    from reme.core.schema.file_system_error import FileSystemError
    from reme.plugins.file_system.runtime.files import ScopedFileOps

    (tmp_path / "project/digest").mkdir(parents=True)
    (tmp_path / "project/digest/alpha.md").write_text("# Alpha\n\nalpha 原始内容保留。\n", encoding="utf-8")
    (tmp_path / "project/digest/beta.md").write_text("# Beta\n\nbeta 字节预算切批。\n", encoding="utf-8")
    calls = []
    _patch_hash_embed(monkeypatch, calls)

    fail_beta = {"on": False}
    orig_read_bytes = ScopedFileOps.read_bytes

    def wrapped_read_bytes(self, path):
        if fail_beta["on"] and "beta.md" in str(path):
            raise FileSystemError("timeout", "simulated read timeout")

        async def gen():
            async for chunk in orig_read_bytes(self, path):
                yield chunk

        return gen()

    monkeypatch.setattr(ScopedFileOps, "read_bytes", wrapped_read_bytes)

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        comp._READ_BATCH_BYTES = 32
        await app.call("recall", query="")
        assert any(r["path"].endswith("beta.md") for r in comp._rows)
        assert any(r["path"].endswith("alpha.md") for r in comp._rows)

        fail_beta["on"] = True
        refreshed = await comp.refresh()
        assert refreshed >= 2
        assert any(r["path"].endswith("beta.md") for r in comp._rows), "unreadable file lost from index"


async def test_recall_cache_instance_isolation_and_legacy_migration(tmp_path, monkeypatch):
    from reme import ReMe

    (tmp_path / "project/digest").mkdir(parents=True)
    (tmp_path / "project/digest/alpha.md").write_text("# Alpha\n\nalpha 缓存隔离。\n", encoding="utf-8")
    _patch_hash_embed(monkeypatch, [])

    def make_multi():
        return ReMe(
            plugins=["file-system"],
            workspace={"root": str(tmp_path)},
            components={
                "recall": {
                    "default": {"backend": "recall", "settings": {"source_dirs": ["project_dir/digest"]}},
                    "extra": {"backend": "recall", "settings": {"source_dirs": ["project_dir/digest"]}},
                }
            },
            jobs={"recall": {"steps": [{"backend": "recall_step", "refs": {"recall": "default"}}]}},
        )

    async with make_multi() as app:
        c1 = await app.component("recall", "default")
        c2 = await app.component("recall", "extra")
        assert c1._dir != c2._dir and c1._dir.name == "default" and c2._dir.name == "extra"
        await c1.refresh()
        await c2.refresh()
        assert (c1._dir / "index.npz").exists() and (c2._dir / "index.npz").exists()

    # Legacy shared path indexes/recall/index.npz is migrated into the component directory.
    c1_cache = c1._dir / "index.npz"
    legacy = c1._dir.parent / "index.npz"
    c1_cache.replace(legacy)
    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        assert comp._rows and not legacy.exists()
        assert (comp._dir / "index.npz").exists()


async def test_recall_legacy_cache_migrates_text_to_sidecar(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    (tmp_path / "project/digest/alpha.md").write_text("# Alpha\n\nalpha 侧车文本迁移。\n", encoding="utf-8")
    _patch_hash_embed(monkeypatch, [])

    async with _make_app(tmp_path) as app:
        assert (await app.call("recall", query="")).success
        comp = await app.component("recall", "default")
        texts = [comp._row_text(index) for index in range(len(comp._rows))]
        with np.load(comp._dir / "index.npz", allow_pickle=False) as data:
            vectors = data["vectors"]
            meta = json.loads(data["meta"].tobytes().decode("utf-8"))
        meta["rows"] = [dict(row, text=text) for row, text in zip(comp._rows, texts)]
        meta.pop("texts", None)
        np.savez(
            comp._dir / "index.npz", vectors=vectors, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
        )

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        assert comp._rows and all("text" not in row for row in comp._rows)
        assert comp._text_file and (comp._dir / comp._text_file).is_file()
        assert [comp._row_text(index) for index in range(len(comp._rows))] == texts
        with np.load(comp._dir / "index.npz", allow_pickle=False) as data:
            migrated = json.loads(data["meta"].tobytes().decode("utf-8"))
        assert all("text" not in row for row in migrated["rows"])
        assert migrated["texts"]["file"] == comp._text_file
        result = await app.call("recall", query="侧车文本迁移", limit=1, refresh=False)
        assert result.success and "侧车文本迁移" in result.metadata["results"][0]["snippet"]


async def test_recall_malformed_cache_and_embedding_payload_rejected(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    (tmp_path / "project/digest/alpha.md").write_text("# Alpha\n\nalpha 异常输入。\n", encoding="utf-8")

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        comp._rows = [{"path": "x", "ls": 1, "le": 1, "h": hashlib.sha256(b"x").hexdigest(), "text": "x"}]
        comp._matrix = _hash_embed(["x"])
        comp._save_cache()
        with np.load(comp._dir / "index.npz", allow_pickle=False) as data:
            vectors = data["vectors"]
        for bad_rows in (["not-a-dict"], [None], [{"path": "x", "text": "x"}], "bad"):
            meta = {"fingerprint": comp._fingerprint, "rows": bad_rows}
            np.savez(
                comp._dir / "index.npz",
                vectors=vectors,
                meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8),
            )
            comp._rows = []
            comp._load_cache()
            assert comp._rows == []

    # Malformed embedding API responses must surface FlowError, not raw TypeError/ValueError.
    for bad_payload in (
        [],
        {"data": "not-a-list"},
        {"data": [None]},
        {"data": [{"index": 0}]},
        {"data": [{"index": 0, "embedding": []}]},
        {"data": [{"index": 1, "embedding": [1.0, 2.0, 3.0]}]},
        {"data": [{"index": "0", "embedding": [1.0, 2.0, 3.0]}]},
    ):

        class FakeResp:
            payload = bad_payload

            def raise_for_status(self):
                return None

            def json(self):
                return self.payload

        class FakeClient:
            async def post(self, *args, **kwargs):
                return FakeResp()

        comp._client = FakeClient()
        with pytest.raises(FlowError):
            await comp._embed(["hello"])


async def test_recall_change_token_skips_unchanged_files_and_persists(tmp_path, monkeypatch):
    from reme.plugins.file_system.runtime.files import ScopedFileOps

    (tmp_path / "project/digest").mkdir(parents=True)
    alpha = tmp_path / "project/digest/alpha.md"
    beta = tmp_path / "project/digest/beta.md"
    alpha.write_text("# Alpha\n\nalpha 第一版内容。\n", encoding="utf-8")
    beta.write_text("# Beta\n\nbeta 稳定内容。\n", encoding="utf-8")

    calls = []
    _patch_hash_embed(monkeypatch, calls)
    read_uris = []
    orig_read_bytes = ScopedFileOps.read_bytes

    def spy_read_bytes(self, path):
        read_uris.append(str(path))

        async def gen():
            async for chunk in orig_read_bytes(self, path):
                yield chunk

        return gen()

    monkeypatch.setattr(ScopedFileOps, "read_bytes", spy_read_bytes)

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        cache_path = comp._dir / "index.npz"
        await comp.refresh()
        assert len(read_uris) == 2 and len(comp._rows) == 2
        assert len(comp._file_meta) == 2

        read_uris.clear()
        calls.clear()
        inode = cache_path.stat().st_ino
        await comp.refresh()
        assert read_uris == [] and calls == []
        assert cache_path.stat().st_ino == inode

        # Modify only alpha: only alpha is read and re-embedded.
        alpha.write_text("# Alpha\n\nalpha 第二版内容已修改且长度不同。\n", encoding="utf-8")
        await comp.refresh()
        assert len(read_uris) == 1 and "alpha.md" in read_uris[0]
        assert sum(len(b) for b in calls) == 1
        texts = " ".join(comp._row_text(index) for index in range(len(comp._rows)))
        assert "第二版内容" in texts and "beta 稳定内容" in texts

        # Delete alpha: its rows and file metadata disappear without touching beta.
        alpha.unlink()
        await comp.refresh()
        assert all("alpha.md" not in r["path"] for r in comp._rows)
        assert all("alpha.md" not in k for k in comp._file_meta)
        assert any("beta.md" in r["path"] for r in comp._rows)

    # Cache reload restores file metadata and skips unchanged reads after restart.
    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        assert comp._file_meta and comp._rows
        read_uris.clear()
        await comp.refresh()
        assert read_uris == []


async def test_recall_overlapping_source_dirs_deduped(tmp_path, monkeypatch):
    from reme import ReMe

    (tmp_path / "project/digest").mkdir(parents=True)
    (tmp_path / "project/digest/alpha.md").write_text("# Alpha\n\nalpha 重叠目录去重。\n", encoding="utf-8")
    _patch_hash_embed(monkeypatch, [])
    app = ReMe(
        plugins=["file-system"],
        workspace={"root": str(tmp_path)},
        components={
            "recall": {
                "default": {
                    "backend": "recall",
                    "settings": {"source_dirs": ["project_dir", "project_dir/digest"]},
                }
            }
        },
        jobs={"recall": {"steps": [{"backend": "recall_step", "refs": {"recall": "default"}}]}},
    )
    async with app:
        comp = await app.component("recall", "default")
        await comp.refresh()
        paths = [r["path"] for r in comp._rows]
        assert len(paths) == len(set(paths)) == 1


async def test_recall_embed_retries_5xx_and_timeout_but_not_4xx(tmp_path, monkeypatch):
    import httpx as real_httpx

    (tmp_path / "project/digest").mkdir(parents=True)
    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")

        async def no_sleep(*args, **kwargs):
            return None

        monkeypatch.setattr("reme.plugins.file_system.components.recall.asyncio.sleep", no_sleep)

        state = {"mode": "503", "count": 0}

        class FakeResp:
            def __init__(self, status):
                self.status = status
                self.status_code = status

            def raise_for_status(self):
                if self.status >= 400:
                    req = real_httpx.Request("POST", "http://test/v1/embeddings")
                    resp = real_httpx.Response(self.status, request=req)
                    raise real_httpx.HTTPStatusError("err", request=req, response=resp)

            def json(self):
                return {"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}]}

        class FakeClient:
            async def aclose(self):
                return None

            async def post(self, *args, **kwargs):
                state["count"] += 1
                if state["mode"] == "timeout":
                    raise real_httpx.ConnectTimeout("simulated timeout")
                if state["mode"] in {"503", "408", "429"} and state["count"] < 3:
                    return FakeResp(503)
                if state["mode"] == "400":
                    return FakeResp(400)
                return FakeResp(200)

        comp._client = FakeClient()
        comp.settings = comp.settings.model_copy(update={"embed_max_retries": 2})

        vec = await comp._embed(["hello"])
        assert vec.shape == (1, 3) and state["count"] == 3

        for status in (408, 429):
            state.update(mode=str(status), count=0)
            vec = await comp._embed(["hello"])
            assert vec.shape == (1, 3) and state["count"] == 3

        state.update(mode="400", count=0)
        with pytest.raises(FlowError):
            await comp._embed(["hello"])
        assert state["count"] == 1

        state.update(mode="timeout", count=0)
        comp.settings = comp.settings.model_copy(update={"embed_max_retries": 1})
        with pytest.raises(FlowError):
            await comp._embed(["hello"])
        assert state["count"] == 2

        with pytest.raises(ValidationError):
            RecallSettings(embed_concurrency=0)
        with pytest.raises(ValidationError):
            RecallSettings(embed_concurrency=9)
        with pytest.raises(ValidationError):
            RecallSettings(embed_group_size=0)


async def test_recall_embedding_dimension_mismatch_raises_flow_error(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    (tmp_path / "project/digest/alpha.md").write_text("# Alpha\n\nalpha 维度测试。\n", encoding="utf-8")
    _patch_hash_embed(monkeypatch, [])

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        await comp.refresh()

        async def wrong_dim(texts):
            return np.ones((len(texts), 64), dtype=np.float32)

        monkeypatch.setattr(comp, "_embed", wrong_dim)
        with pytest.raises(FlowError):
            await comp.search("alpha", 2, False)

        async def wrong_doc_dim(texts):
            return np.ones((len(texts), 64), dtype=np.float32)

        monkeypatch.setattr(comp, "_embed", wrong_doc_dim)
        (tmp_path / "project/digest/alpha.md").write_text(
            "# Alpha\n\nalpha 维度测试修改后的新文本。\n", encoding="utf-8"
        )
        with pytest.raises(FlowError):
            await comp.refresh()


async def test_recall_embed_cross_batch_dim_and_parallel_cancel(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")

        # Cross-batch inconsistent dimensions must raise FlowError, never raw ValueError.
        calls = []

        async def mixed_dim(texts):
            calls.append(len(texts))
            dim = 4 if len(calls) == 1 else 8
            return np.ones((len(texts), dim), dtype=np.float32)

        monkeypatch.setattr(comp, "_embed_batch", mixed_dim)
        comp.settings = comp.settings.model_copy(update={"batch_size": 1})
        with pytest.raises(FlowError) as err:
            await comp._embed(["a", "b"])
        assert err.value.code == "embedding_dim_mismatch"

        # Concurrency limit and input ordering.
        active = 0
        max_active = 0

        async def ordered_slow(chunk):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                if chunk[0] == "t0":
                    await asyncio.sleep(0.08)
                else:
                    await asyncio.sleep(0.02)
                vec = np.zeros((1, 5), dtype=np.float32)
                vec[0, int(chunk[0][1:])] = 1.0
                return vec
            finally:
                active -= 1

        monkeypatch.setattr(comp, "_embed", ordered_slow)
        comp.settings = comp.settings.model_copy(update={"embed_concurrency": 2, "batch_size": 1})
        out = await comp._embed_group([f"t{i}" for i in range(5)])
        assert out.shape == (5, 5)
        assert list(np.argmax(out, axis=1)) == [0, 1, 2, 3, 4], "gather must preserve slice order"
        assert max_active <= 2

        # Failure must cancel sibling slices and propagate the original FlowError.
        cancelled = []

        async def fail_and_sleep(chunk):
            if chunk[0] == "bad":
                await asyncio.sleep(0.02)
                raise FlowError("embedding_unavailable", "simulated slice failure")
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                cancelled.append(chunk[0])
                raise
            return np.ones((1, 4), dtype=np.float32)

        monkeypatch.setattr(comp, "_embed", fail_and_sleep)
        comp.settings = comp.settings.model_copy(update={"embed_concurrency": 3, "batch_size": 1})
        with pytest.raises(FlowError) as err2:
            await comp._embed_group(["slow1", "slow2", "bad"])
        assert err2.value.code == "embedding_unavailable"
        assert set(cancelled) == {"slow1", "slow2"}


async def test_recall_refresh_mid_failure_rolls_back_memory(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    alpha = tmp_path / "project/digest/alpha.md"
    alpha.write_text("# Alpha\n\nalpha 初始旧文本。\n", encoding="utf-8")
    calls = []
    _patch_hash_embed(monkeypatch, calls)

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        await comp.refresh()
        old_texts = [comp._row_text(index) for index in range(len(comp._rows))]
        old_count = len(comp._rows)

        # Long enough file to produce multiple chunks across groups of size 1.
        long_body = "\n\n".join(f"## 段{i}\n\n新增正文段落{i} " + ("字" * 220) for i in range(6)) + "\n"
        alpha.write_text("# Alpha\n\n" + long_body, encoding="utf-8")
        comp.settings = comp.settings.model_copy(update={"embed_group_size": 1, "batch_size": 1})

        orig_embed = RecallComponent._embed.__get__(comp, RecallComponent)
        group_calls = {"n": 0}

        async def flaky_second_group(texts):
            group_calls["n"] += 1
            if group_calls["n"] >= 2:
                raise FlowError("embedding_unavailable", "simulated mid-refresh outage")
            return await orig_embed(texts)

        monkeypatch.setattr(comp, "_embed", flaky_second_group)
        with pytest.raises(FlowError):
            await comp.refresh()

        assert comp._rows and [comp._row_text(index) for index in range(len(comp._rows))] == old_texts
        assert len(comp._rows) == old_count
        assert all(
            "新增正文段落" not in comp._row_text(index) for index in range(len(comp._rows))
        ), "partial index leaked after failed refresh"

        # embedding_dim_mismatch is not degraded silently in search(refresh=True).
        async def dim_mismatch_refresh():
            raise FlowError("embedding_dim_mismatch", "simulated dim mismatch")

        monkeypatch.setattr(comp, "refresh", dim_mismatch_refresh)
        with pytest.raises(FlowError):
            await comp.search("alpha", 2, True)


async def test_recall_failed_refresh_keeps_disk_checkpoint_sidecar(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    alpha = tmp_path / "project/digest/alpha.md"
    alpha.write_text("# Alpha\n\nalpha 初始旧文本。\n", encoding="utf-8")
    calls = []
    _patch_hash_embed(monkeypatch, calls)

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        await comp.refresh()
        old_texts = [comp._row_text(index) for index in range(len(comp._rows))]
        old_sidecar = comp._text_file

    long_body = "\n\n".join(f"## 段{i}\n\ncheckpoint 正文{i} " + ("字" * 220) for i in range(6)) + "\n"
    alpha.write_text("# Alpha\n\n" + long_body, encoding="utf-8")

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        comp.settings = comp.settings.model_copy(update={"embed_group_size": 1, "batch_size": 1})
        original_embed = comp._embed
        group_calls = {"n": 0}

        async def fail_second_group(texts):
            group_calls["n"] += 1
            if group_calls["n"] >= 2:
                raise FlowError("embedding_unavailable", "simulated outage after checkpoint")
            return await original_embed(texts)

        monkeypatch.setattr(comp, "_embed", fail_second_group)
        with pytest.raises(FlowError):
            await comp.refresh()

        assert [comp._row_text(index) for index in range(len(comp._rows))] == old_texts
        with np.load(comp._dir / "index.npz", allow_pickle=False) as data:
            meta = json.loads(data["meta"].tobytes().decode("utf-8"))
        checkpoint_sidecar = meta["texts"]["file"]
        assert checkpoint_sidecar != old_sidecar
        assert (comp._dir / checkpoint_sidecar).is_file()
        assert (comp._dir / old_sidecar).is_file()

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        assert comp._text_file == checkpoint_sidecar
        assert len(comp._rows) > 0
        texts = [comp._row_text(index) for index in range(len(comp._rows))]
        assert all(texts) and any("checkpoint 正文0" in text for text in texts)
        result = await app.call("recall", query="checkpoint 正文0", limit=1, refresh=False)
        assert result.success and "checkpoint 正文" in result.metadata["results"][0]["snippet"]

        await comp.refresh()
        refreshed_texts = [comp._row_text(index) for index in range(len(comp._rows))]
        assert all("checkpoint 正文" in text for text in refreshed_texts)
        assert sorted(path.name for path in comp._dir.glob("texts-*.bin")) == [comp._text_file]


async def test_recall_file_meta_chunks_mismatch_reloads_file(tmp_path, monkeypatch):
    from reme.plugins.file_system.runtime.files import ScopedFileOps

    (tmp_path / "project/digest").mkdir(parents=True)
    (tmp_path / "project/digest/alpha.md").write_text("# Alpha\n\nalpha 元数据一致性内容。\n", encoding="utf-8")
    (tmp_path / "project/digest/beta.md").write_text("# Beta\n\nbeta 未变仍跳过。\n", encoding="utf-8")
    _patch_hash_embed(monkeypatch, [])

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        await comp.refresh()
        for entry in comp._file_meta.values():
            assert entry["chunks"] >= 1

        # Tamper persisted files metadata: alpha has mismatched chunk count, beta stays consistent.
        with np.load(comp._dir / "index.npz", allow_pickle=False) as data:
            vectors = data["vectors"]
            meta = json.loads(data["meta"].tobytes().decode("utf-8"))
        for uri, entry in meta["files"].items():
            if uri.endswith("alpha.md"):
                entry["chunks"] = entry["chunks"] + 5
        tmp_npz = comp._dir / "tampered.npz"
        np.savez(tmp_npz, vectors=vectors, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
        tmp_npz.replace(comp._dir / "index.npz")

    async with _make_app(tmp_path) as reopened:
        comp = await reopened.component("recall", "default")
        assert comp._rows, "rows should still load from valid rows section"
        assert all("alpha.md" not in k for k in comp._file_meta), "mismatched chunks entry must be dropped on load"
        assert any("beta.md" in k for k in comp._file_meta)

        read_uris = []
        orig_read = ScopedFileOps.read_bytes

        def spy_read(self, path):
            read_uris.append(str(path))

            async def gen():
                async for chunk in orig_read(self, path):
                    yield chunk

            return gen()

        monkeypatch.setattr(ScopedFileOps, "read_bytes", spy_read)
        await comp.refresh()
        assert any("alpha.md" in u for u in read_uris), "file with dropped file_meta must be re-read"
        assert not any("beta.md" in u for u in read_uris), "untouched valid file should still be skipped"
        assert len(comp._file_meta) == 2


async def test_recall_min_score_and_structured_snippets(tmp_path, monkeypatch):
    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        comp._rows = [
            {"path": "remefs://global/high.md", "ls": 2, "le": 4, "h": "a", "text": "高分片段"},
            {"path": "remefs://global/low.md", "ls": 5, "le": 7, "h": "b", "text": "低分片段"},
        ]
        comp._matrix = np.asarray([[1.0, 0.0], [0.25, 0.0]], dtype=np.float32)
        comp.settings = comp.settings.model_copy(update={"min_score": 0.5})

        async def query_vector(texts):
            return np.asarray([[1.0, 0.0]], dtype=np.float32)

        monkeypatch.setattr(comp, "_embed", query_vector)
        _answer, results = await comp.search("query", 3, False)
        assert results == [
            {
                "path": "remefs://global/high.md",
                "score": 1.0,
                "line_start": 2,
                "line_end": 4,
                "snippet": "高分片段",
            }
        ]


async def test_recall_stale_cache_save_is_discarded_and_temp_files_are_cleaned(tmp_path, monkeypatch):
    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        old_rows = [{"path": "old", "ls": 1, "le": 1, "h": "old", "text": "old"}]
        new_rows = [{"path": "new", "ls": 1, "le": 1, "h": "new", "text": "new"}]
        old_matrix = _hash_embed(["old"])
        new_matrix = _hash_embed(["new"])
        entered = threading.Event()
        release = threading.Event()
        original_savez = np.savez

        def blocked_savez(*args, **kwargs):
            result = original_savez(*args, **kwargs)
            entered.set()
            release.wait(5)
            return result

        comp._save_version = 1
        monkeypatch.setattr(np, "savez", blocked_savez)
        stale = threading.Thread(target=comp._save_cache, args=(old_rows, old_matrix, {}, 1))
        stale.start()
        await asyncio.to_thread(entered.wait)
        try:
            monkeypatch.setattr(np, "savez", original_savez)
            comp._save_version = 2
            await asyncio.to_thread(comp._save_cache, new_rows, new_matrix, {}, 2)
        finally:
            release.set()
        await asyncio.to_thread(stale.join)

        with np.load(comp._dir / "index.npz", allow_pickle=False) as data:
            meta = json.loads(data["meta"].tobytes().decode("utf-8"))
        assert meta["rows"] == new_rows
        assert list(comp._dir.glob(".index-*.tmp")) == []


async def test_recall_metadata_is_embedded_per_chunk_without_changing_snippets(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    path = tmp_path / "project/digest/alpha.md"
    path.write_text(
        "---\nname: Alpha metadata\ndescription: 旧描述\nmemory_tags: [reme, recall]\n---\n"
        + "\n\n".join(f"## 第 {i} 节\n\n正文 {i} " + ("内容" * 120) for i in range(3)),
        encoding="utf-8",
    )
    calls = []
    _patch_hash_embed(monkeypatch, calls)

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        comp.settings = comp.settings.model_copy(update={"chunk_chars": 300, "chunk_overlap": 40})
        await comp.refresh()
        embedded = [text for batch in calls for text in batch]
        assert len(embedded) == len(comp._rows) >= 3
        assert all(
            text.startswith("Title: Alpha metadata\nDescription: 旧描述\nTags: reme, recall\n\n") for text in embedded
        )
        assert all(
            "Description:" not in comp._row_text(index) and "Tags:" not in comp._row_text(index)
            for index in range(len(comp._rows))
        )

        result = await app.call("recall", query="正文 1", limit=1)
        snippet = result.metadata["results"][0]["snippet"]
        assert "Title: Alpha metadata" not in snippet and "正文 1" in snippet

        previous = {row["ls"]: (row["h"], row["eh"]) for row in comp._rows}
        path.write_text(path.read_text(encoding="utf-8").replace("旧描述", "新描述"), encoding="utf-8")
        calls.clear()
        await comp.refresh()
        assert len([text for batch in calls for text in batch]) == len(comp._rows)
        assert all(row["eh"] != previous[row["ls"]][1] for row in comp._rows)
        assert any(row["h"] == previous[row["ls"]][0] for row in comp._rows)


async def test_recall_same_body_with_different_metadata_does_not_share_vectors(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    for name, description in (("a", "第一主题"), ("b", "第二主题")):
        (tmp_path / f"project/digest/{name}.md").write_text(
            f"---\nname: Shared\ndescription: {description}\n---\n# 共同标题\n\n完全相同的正文。\n",
            encoding="utf-8",
        )
    calls = []
    _patch_hash_embed(monkeypatch, calls)

    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        await comp.refresh()
        embedded = [text for batch in calls for text in batch]
        assert len(embedded) == 2
        assert len({row["eh"] for row in comp._rows}) == 2
        assert all(
            row["h"] == hashlib.sha256(comp._row_text(index).encode()).hexdigest()
            for index, row in enumerate(comp._rows)
        )


async def test_recall_status_reports_counts_and_refresh_metadata(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    (tmp_path / "project/digest/alpha.md").write_text("# Alpha\n\nalpha 正文。\n", encoding="utf-8")
    calls = []
    _patch_hash_embed(monkeypatch, calls)
    async with _make_app(tmp_path) as app:
        comp = await app.component("recall", "default")
        await comp.refresh()
        status = comp.status()
        assert status["available"] is True
        assert status["indexed_chunks"] == len(comp._rows) > 0
        assert status["indexed_files"] == 1
        assert status["refreshing"] is False
        assert status["progress"] is None
        assert status["last_refresh_at"]
        assert status["last_refresh_seconds"] >= 0
        assert status["last_error"] is None
        assert status["cache_updated_at"]


async def test_recall_excludes_matching_paths(tmp_path, monkeypatch):
    (tmp_path / "project/digest").mkdir(parents=True)
    (tmp_path / "project/digest/keep.md").write_text("# Keep\n\n保留的正文。\n", encoding="utf-8")
    (tmp_path / "project/digest/2026-10-10.md").write_text("# Day\n\n按天汇总。\n", encoding="utf-8")
    calls = []
    _patch_hash_embed(monkeypatch, calls)
    from reme import ReMe

    app = ReMe(
        plugins=["file-system"],
        workspace={"root": str(tmp_path)},
        components={
            "recall": {
                "default": {
                    "backend": "recall",
                    "settings": {
                        "source_dirs": ["project_dir/digest"],
                        "exclude_patterns": [r"2026-\d{2}-\d{2}\.md$"],
                    },
                }
            }
        },
        jobs={"recall": {"steps": [{"backend": "recall_step", "refs": {"recall": "default"}}]}},
    )
    async with app as running:
        await running.call("recall", query="")
        comp = await running.component("recall", "default")
        paths = {row["path"] for row in comp._rows}
        assert any(p.endswith("keep.md") for p in paths)
        assert not any(p.endswith("2026-10-10.md") for p in paths)


async def test_recall_path_prefixes_and_noop_refresh_reuse_matrix(tmp_path, monkeypatch):
    (tmp_path / "project/alpha").mkdir(parents=True)
    (tmp_path / "project/beta").mkdir(parents=True)
    (tmp_path / "project/alpha/a.md").write_text("# Alpha\n\nalpha 发布前校验哈希。\n", encoding="utf-8")
    (tmp_path / "project/beta/b.md").write_text("# Beta\n\nbeta 网络代理配置。\n", encoding="utf-8")

    calls = []
    _patch_hash_embed(monkeypatch, calls)
    from reme import ReMe

    app = ReMe(
        plugins=["file-system"],
        workspace={"root": str(tmp_path)},
        components={"recall": {"default": {"backend": "recall", "settings": {"source_dirs": ["project_dir"]}}}},
        jobs={"recall": {"steps": [{"backend": "recall_step", "refs": {"recall": "default"}}]}},
    )
    async with app:
        assert (await app.call("recall", query="")).success
        comp = await app.component("recall", "default")
        matrix_before, rows_before = comp._matrix, comp._rows

        def forbid_assemble(_self, _desired):
            raise AssertionError("no-op refresh must not reassemble matrix")

        monkeypatch.setattr(RecallComponent, "_assemble", forbid_assemble)
        again = await app.call("recall", query="", refresh=True)
        assert again.success and comp._matrix is matrix_before and comp._rows is rows_before

        scoped = await app.call("recall", query="alpha", limit=5, path_prefixes=["project/alpha"], refresh=False)
        assert scoped.success and scoped.metadata["results"]
        assert all(row["path"].endswith("alpha/a.md") for row in scoped.metadata["results"])

        scoped_uri = await app.call(
            "recall", query="beta", limit=5, path_prefixes=["remefs://project/beta"], refresh=False
        )
        assert scoped_uri.success and scoped_uri.metadata["results"]
        assert all(row["path"].endswith("beta/b.md") for row in scoped_uri.metadata["results"])

        empty = await app.call("recall", query="alpha", path_prefixes=["remefs://project/missing"], refresh=False)
        assert empty.success and empty.metadata["results"] == []
