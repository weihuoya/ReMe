#!/usr/bin/env python3
"""Patch Kimi Code so UserPromptSubmit hook context (ReMe recall) is shown in the web UI.

Kimi Code (npm package `@moonshot-ai/kimi-code` 2.11.x / 2.12.0) only renders
`model_context` items (reminders / skills / hook text) in the web UI when debug
mode and "Show hidden context" are both enabled. This script applies three
minimal edits so the recall block from the `UserPromptSubmit` hook is always
visible under its user message, without debug mode and without pulling full
debug turns into the conversation feed:

  server (`dist/app.mjs` on 2.12.0+, `dist/main.mjs` on 2.11.x):
    1. `recordModelContext` stores `source === "hook"` items directly in the
       turn's regular `items` list (instead of only in `state.modelContext`),
       so ordinary turns carry the small hook item. Debug turns are unaffected
       (no duplicate item).
    2. `isModelContextEvent` lets ordinary subscribers receive `item.ended`
       events for hook items, so live turns show the recall row immediately.

  web client (`web-dist` main chunk):
    3. The conversation projector renders `model_context` cues whose
       `source === "hook"` even when `debugContext` is off. All other hidden
       context (reminders / skills / system prompt / tools) stays hidden.

Why not UI extensions (`ui_plugins`): as of 2.12.0 they are behind the canary-only
`ui_plugins` experimental flag and their slots (`pages`, `panels`, `sessionCards`
in the session info rail, `toolRenderers` / thinking actions) cannot render a
context cue inline under a user message in the chat feed.

The web main chunk is patched IN PLACE (its file name does not change and no
other file is rewritten). Every chunk in `web-dist` imports the main chunk by
its original name, so the patched main chunk and cached auxiliary chunks share
one module instance. Do NOT rename the main chunk: renaming it makes cached
auxiliary chunks (still importing the old name) load a second, unpatched main
chunk whose entry code re-mounts the app (`createApp(...).mount("#app")`),
which looks like a full-page reload the first time a lazy chunk is expanded.

Because the main chunk URL keeps its immutable-cache file name, a browser that
already cached the unpatched main chunk needs ONE hard refresh
(Ctrl+Shift+R) to pick up the patched content. After that, dynamic imports
from cached auxiliary chunks resolve to the same patched module. `index.html`
is served `no-cache`, so normal refreshes work. The server patch takes effect
after restarting `kimi web` (`systemctl restart rockdash-kimi` on this host).

npm upgrades replace `dist/` and `web-dist`; re-run this script after
upgrading `@moonshot-ai/kimi-code`. The script exits without writing files if
its exact patterns no longer match (e.g. native non-debug hook rendering).

Usage:
  python3 scripts/patch_kimi_web.py            # apply (idempotent)
  python3 scripts/patch_kimi_web.py --status   # show patch state
  python3 scripts/patch_kimi_web.py --revert   # restore latest backup
  python3 scripts/patch_kimi_web.py --pkg <kimi-code package root>
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PACKAGE_NAME = "@moonshot-ai/kimi-code"
BACKUP_ROOT = Path.home() / ".kimi-code" / "kimi-web-patch" / "backups"
KEEP_BACKUPS = 3

# --- server patches (dist/app.mjs on 2.12.0+, dist/main.mjs on 2.11.x) -------

SERVER_PATCHES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r'\tif \(turn === void 0\) \{\n'
            r'\t\tstate\.pendingModelContext\.push\(item\);\n'
            r'\t\treturn;\n'
            r'\t\}\n'
            r'\tconst entries = state\.modelContext\[turn\.turn_id\] \?\? \[\];'
        ),
        '\tif (turn === void 0) {\n'
        '\t\tstate.pendingModelContext.push(item);\n'
        '\t\treturn;\n'
        '\t}\n'
        '\tif (fields.source === "hook") {\n'
        '\t\tturn.items.push(item);\n'
        '\t\treturn;\n'
        '\t}\n'
        '\tconst entries = state.modelContext[turn.turn_id] ?? [];',
    ),
    (
        re.compile(
            r'return event\.type === "model_context\.snapshot" \|\| '
            r'event\.type === "item\.ended" && event\.item\.type === "model_context";'
        ),
        'return event.type === "model_context.snapshot" || '
        'event.type === "item.ended" && event.item.type === "model_context" '
        '&& event.item.source !== "hook";',
    ),
]

SERVER_MARKERS = (
    'if (fields.source === "hook") {',
    'event.item.source !== "hook"',
)

# --- web client patch (web-dist main chunk) ---------------------------------

WEB_PATCH = re.compile(
    r'case"model_context":\{if\(([A-Za-z_$][\w$]*)\.debugContext!==!0\)break;'
    r'(const [A-Za-z_$][\w$]*=[A-Za-z_$][\w$]*\(([A-Za-z_$][\w$]*)\);)'
)
WEB_REPLACEMENT = r'case"model_context":{if(\1.debugContext!==!0&&\3.source!=="hook")break;\2'
WEB_MARKER = '.source!=="hook")break;'


def die(message: str) -> "NoReturn":  # type: ignore[name-defined]
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(1)


def resolve_pkg_root(explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not (root / "package.json").is_file():
            die(f"--pkg is not a package root: {root}")
        return root
    kimi = shutil.which("kimi")
    if kimi:
        real = Path(kimi).resolve()
        if real.name == "main.mjs" and real.parent.name == "dist":
            root = real.parent.parent
            if (root / "package.json").is_file():
                return root
    npm = shutil.which("npm")
    if npm:
        out = subprocess.run([npm, "root", "-g"], capture_output=True, text=True, check=False)
        if out.returncode == 0:
            root = Path(out.stdout.strip()) / "@moonshot-ai" / "kimi-code"
            if (root / "package.json").is_file():
                return root
    die(f"cannot locate {PACKAGE_NAME}; pass --pkg <package root>")


def read_version(pkg: Path) -> str:
    import json

    try:
        return json.loads((pkg / "package.json").read_text(encoding="utf-8"))["version"]
    except Exception:
        return "unknown"


def find_main_chunk(pkg: Path) -> Path:
    web = pkg / "web-dist"
    index = web / "index.html"
    if not index.is_file():
        die(f"web-dist/index.html not found under {pkg}")
    html = index.read_text(encoding="utf-8")
    m = re.search(r'src="/(assets/index-[^"]+\.js)"', html)
    if not m:
        die("cannot find main chunk <script src> in web-dist/index.html")
    chunk = web / m.group(1)
    if not chunk.is_file():
        die(f"main chunk missing: {chunk}")
    return chunk


def main_chunk_files(pkg: Path) -> list[Path]:
    assets = pkg / "web-dist" / "assets"
    if not assets.is_dir():
        return []
    hits = []
    for path in sorted(assets.glob("*.js")):
        try:
            if "createApp(" in path.read_text(encoding="utf-8", errors="replace"):
                hits.append(path)
        except OSError:
            continue
    return hits


def server_bundle(pkg: Path) -> Path:
    app = pkg / "dist" / "app.mjs"
    if app.is_file() and "function recordModelContext(" in app.read_text(encoding="utf-8", errors="replace"):
        return app
    return pkg / "dist" / "main.mjs"


def server_state(main: Path) -> str:
    text = main.read_text(encoding="utf-8")
    if all(marker in text for marker in SERVER_MARKERS):
        return "patched"
    counts = [sum(1 for _ in p.finditer(text)) for p, _ in SERVER_PATCHES]
    if counts == [1, 1]:
        return "patchable"
    return f"unknown(match counts: {counts})"


def web_state(chunk: Path) -> str:
    text = chunk.read_text(encoding="utf-8")
    if WEB_MARKER in text:
        return "patched"
    if len(WEB_PATCH.findall(text)) == 1:
        return "patchable"
    return f"unknown(match counts: {len(WEB_PATCH.findall(text))})"


def verify_js_syntax(path: Path) -> None:
    node = shutil.which("node")
    if not node:
        return
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / (path.stem + ".mjs")
        shutil.copyfile(path, probe)
        res = subprocess.run([node, "--check", str(probe)], capture_output=True, text=True)
        if res.returncode != 0:
            die(f"syntax check failed for {path.name}: {res.stderr.strip()[:400]}")


def backup_dirs() -> list[Path]:
    if not BACKUP_ROOT.is_dir():
        return []
    return sorted(
        (p for p in BACKUP_ROOT.iterdir() if p.is_dir()),
        key=lambda p: (p.stat().st_mtime_ns, p.name),
    )


def make_backup(pkg: Path, version: str, *, main: bool, web: bool) -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = BACKUP_ROOT / f"{version}-{stamp}"
    dest.mkdir(parents=True, exist_ok=False)
    if main:
        bundle = server_bundle(pkg)
        shutil.copyfile(bundle, dest / f"dist-{bundle.name}")
    if web:
        shutil.copytree(pkg / "web-dist", dest / "web-dist")
    backups = backup_dirs()
    for old in backups[:-KEEP_BACKUPS]:
        shutil.rmtree(old, ignore_errors=True)
    return dest


def latest_backup() -> Path | None:
    dirs = backup_dirs()
    return dirs[-1] if dirs else None


def atomic_write_text(path: Path, text: str, *, check_js: bool = False) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", text=True)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        if path.exists():
            shutil.copymode(path, tmp_path)
        if check_js:
            verify_js_syntax(tmp_path)
        os.replace(tmp_path, path)
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass


def apply_server_patch(pkg: Path) -> bool:
    main = server_bundle(pkg)
    state = server_state(main)
    if state == "patched":
        return False
    if state != "patchable":
        die(f"server patch patterns not found exactly once in {main} ({state}); this kimi-code version needs an updated patch script")
    text = main.read_text(encoding="utf-8")
    patched = text
    for pattern, replacement in SERVER_PATCHES:
        patched, n = pattern.subn(replacement, patched)
        if n != 1:
            die(f"unexpected match count {n} while applying server patch {pattern.pattern[:60]}")
    if not all(marker in patched for marker in SERVER_MARKERS):
        die("patched server bundle is missing expected markers")
    atomic_write_text(main, patched, check_js=True)
    return True


def apply_web_patch(pkg: Path) -> bool:
    chunk = find_main_chunk(pkg)
    state = web_state(chunk)
    if state == "patched":
        return False
    if state != "patchable":
        die(f"web patch pattern not found exactly once in {chunk} ({state}); this kimi-code version needs an updated patch script")
    text = chunk.read_text(encoding="utf-8")
    patched, n = WEB_PATCH.subn(WEB_REPLACEMENT, text)
    if n != 1 or WEB_MARKER not in patched:
        die("failed to apply web patch")
    atomic_write_text(chunk, patched, check_js=True)
    return True


def apply_patch(pkg: Path) -> int:
    version = read_version(pkg)
    main = server_bundle(pkg)
    chunk = find_main_chunk(pkg)
    need_server = server_state(main) != "patched"
    need_web = web_state(chunk) != "patched"
    if not need_server and not need_web:
        print(f"already patched (v{version}, server + web)")
        return 0
    if need_web:
        extra_mains = [p for p in main_chunk_files(pkg) if p != chunk]
        if extra_mains:
            names = ", ".join(p.name for p in extra_mains)
            die(
                f"duplicate main chunks next to {chunk.name}: {names}; "
                "restore the original web-dist first (e.g. --revert) before patching"
            )
    backup = make_backup(pkg, version, main=True, web=True)
    if need_server:
        apply_server_patch(pkg)
        print(f"patched server: dist/{main.name} (hook model_context in ordinary turns + live hook events)")
    if need_web:
        apply_web_patch(pkg)
        print(f"patched web in place: {chunk.name} (hard-refresh once to replace the cached old chunk)")
    print(f"backup: {backup}")
    print("done. restart kimi web for the server patch (`systemctl restart rockdash-kimi`), then hard-refresh the page once.")
    return 0


def revert(pkg: Path) -> int:
    backup = latest_backup()
    if backup is None:
        die(f"no backup found under {BACKUP_ROOT}")
    version = read_version(pkg)
    if not backup.name.startswith(f"{version}-"):
        die(f"latest backup {backup.name} does not match package version {version}")
    web_bak = backup / "web-dist"
    restored_server = False
    for candidate in sorted(backup.glob("dist-*.mjs")):
        name = candidate.name.removeprefix("dist-")
        shutil.copyfile(candidate, pkg / "dist" / name)
        print(f"restored dist/{name}")
        restored_server = True
    if not restored_server:
        die(f"backup {backup} contains no dist-*.mjs server bundle")
    if web_bak.is_dir():
        target = pkg / "web-dist"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(web_bak, target)
        print("restored web-dist")
    print(f"from {backup}")
    return 0


def status(pkg: Path) -> int:
    version = read_version(pkg)
    main = server_bundle(pkg)
    chunk = find_main_chunk(pkg)
    print(f"package:   {pkg}")
    print(f"version:   {version}")
    print(f"server:    {server_state(main)} (dist/{main.name})")
    print(f"web:       {web_state(chunk)} ({chunk.name})")
    extra_mains = [p.name for p in main_chunk_files(pkg) if p != chunk]
    if extra_mains:
        print(f"WARNING:   duplicate main chunks present: {', '.join(extra_mains)}")
    backup = latest_backup()
    print(f"backup:    {backup if backup else 'none'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pkg", help=f"{PACKAGE_NAME} package root (default: resolve from `kimi`)")
    parser.add_argument("--status", action="store_true", help="show patch state")
    parser.add_argument("--revert", action="store_true", help="restore latest backup")
    args = parser.parse_args()
    pkg = resolve_pkg_root(args.pkg)
    if args.status:
        return status(pkg)
    if args.revert:
        return revert(pkg)
    return apply_patch(pkg)


if __name__ == "__main__":
    raise SystemExit(main())
