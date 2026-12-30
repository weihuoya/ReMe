"""Offline checks for the Kimi Web recall display patch."""

import json
import os

import pytest

from scripts import patch_kimi_web as patch


def make_pkg(tmp_path):
    pkg = tmp_path / "kimi-code"
    (pkg / "dist").mkdir(parents=True)
    (pkg / "web-dist/assets").mkdir(parents=True)
    (pkg / "package.json").write_text(json.dumps({"version": "2.11.1"}), encoding="utf-8")
    (pkg / "dist/main.mjs").write_text("export {};\n", encoding="utf-8")
    (pkg / "web-dist/index.html").write_text(
        '<script src="/assets/index-old.js"></script>', encoding="utf-8"
    )
    (pkg / "web-dist/assets/index-old.js").write_text(
        'switch(x){case"model_context":{if(a.debugContext!==!0)break;const b=Cvt(c);}}', encoding="utf-8"
    )
    return pkg


def test_backup_order_and_revert_version_guard(tmp_path, monkeypatch):
    pkg = make_pkg(tmp_path)
    backup_root = tmp_path / "backups"
    monkeypatch.setattr(patch, "BACKUP_ROOT", backup_root)
    current = backup_root / "2.11.1-20261201-000000"
    older_version = backup_root / "2.9.0-20261230-000000"
    current.mkdir(parents=True)
    older_version.mkdir()
    os.utime(current, (100, 100))
    os.utime(older_version, (200, 200))

    assert patch.latest_backup() == older_version
    main = pkg / "dist/main.mjs"
    before = main.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        patch.revert(pkg)
    assert main.read_text(encoding="utf-8") == before


def test_apply_patch_backs_up_server_and_web_together(tmp_path, monkeypatch):
    pkg = make_pkg(tmp_path)
    captured = {}
    monkeypatch.setattr(patch, "package_supports_ui_plugins", lambda _pkg: False)
    monkeypatch.setattr(patch, "server_state", lambda _main: "patched")
    monkeypatch.setattr(patch, "web_state", lambda _chunk: "patchable")
    monkeypatch.setattr(patch, "apply_web_patch", lambda _pkg: True)

    def fake_backup(_pkg, _version, *, main, web):
        captured.update(main=main, web=web)
        return tmp_path / "backup"

    monkeypatch.setattr(patch, "make_backup", fake_backup)
    assert patch.apply_patch(pkg) == 0
    assert captured == {"main": True, "web": True}


def test_web_patch_updates_main_chunk_in_place(tmp_path):
    pkg = make_pkg(tmp_path)
    assert patch.apply_web_patch(pkg) is True
    chunk = patch.find_main_chunk(pkg)
    assert chunk.name == "index-old.js"
    assert "index-old.js" in (pkg / "web-dist/index.html").read_text(encoding="utf-8")
    assert patch.web_state(chunk) == "patched"
    assert patch.apply_web_patch(pkg) is False


def test_web_patch_syntax_failure_preserves_live_files(tmp_path, monkeypatch):
    pkg = make_pkg(tmp_path)
    monkeypatch.setattr(patch, "verify_js_syntax", lambda _path: (_ for _ in ()).throw(SystemExit(1)))
    with pytest.raises(SystemExit):
        patch.apply_web_patch(pkg)
    assert (pkg / "web-dist/assets/index-old.js").is_file()
    assert "index-old.js" in (pkg / "web-dist/index.html").read_text(encoding="utf-8")
    assert list((pkg / "web-dist/assets").glob(".*.tmp")) == []
