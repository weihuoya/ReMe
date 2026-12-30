"""Nuitka entry point for the standalone Kimi bundle.

Targets the `kimi` preset (`python` sandbox tool disabled). The sandbox script runner
(`file_system/python/worker.py` invoked as a path script) is not packaged by Nuitka and is
unsupported in compiled mode. Daemon/task workers (`-m` module spawns) are redirected to
`--run-module` and run via direct worker entry calls.
"""

import asyncio
import json
import sys

_EXECUTABLE = sys.executable
_IS_COMPILED = "__compiled__" in globals() or getattr(sys, "frozen", False)


def _install_subprocess_redirect():
    original_exec = asyncio.create_subprocess_exec

    async def exec_with_module_support(program, *args, **kwargs):
        if str(program) == _EXECUTABLE and len(args) >= 2 and args[0] == "-m":
            return await original_exec(_EXECUTABLE, "--run-module", args[1], *args[2:], **kwargs)
        return await original_exec(program, *args, **kwargs)

    asyncio.create_subprocess_exec = exec_with_module_support


def _install_metadata_fallback():
    """Nuitka metadata lookup uses exact dict keys; retry hyphen/underscore variants."""
    import importlib.metadata as md

    original_distribution = md.distribution

    def flexible_distribution(name):
        try:
            return original_distribution(name)
        except md.PackageNotFoundError:
            variants = (name.replace("-", "_"), name.replace("_", "-"))
            for alt in variants:
                if alt != name:
                    try:
                        return original_distribution(alt)
                    except md.PackageNotFoundError:
                        continue
            raise

    md.distribution = flexible_distribution


def main():
    if _IS_COMPILED:
        _install_metadata_fallback()
        _install_subprocess_redirect()
    if len(sys.argv) >= 3 and sys.argv[1] in ("-m", "--run-module"):
        module = sys.argv[2]
        sys.argv = [module, *sys.argv[3:]]
        if module == "reme_app.daemon.worker":
            from reme_app.daemon import worker

            asyncio.run(worker.run(json.loads(sys.stdin.buffer.readline())))
            return
        if module == "reme_app.daemon.task_worker":
            from reme_app.daemon import task_worker

            task_worker.main()
            return
        raise SystemExit(f"unsupported compiled worker module: {module}")
    from reme import ReMe

    ReMe.cli()


if __name__ == "__main__":
    main()
