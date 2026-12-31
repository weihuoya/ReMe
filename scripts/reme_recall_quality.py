#!/usr/bin/env python3
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

_RESULT = re.compile(r"^\d+\. \[([^]]+):[0-9]+-[0-9]+\]", re.MULTILINE)


def evaluate(samples, runner):
    rows = []
    for sample in samples:
        context = runner(sample["prompt"])
        paths = _RESULT.findall(context)
        expected = tuple(sample.get("expected_sessions", ()))
        expected_paths = tuple(p.lower() for p in sample.get("expected_paths", ()))
        relevant = [
            any(session in path for session in expected) or any(p in path.lower() for p in expected_paths)
            for path in paths
        ]
        forbidden = tuple(sample.get("forbidden_sessions", ()))
        forbidden_hits = sum(any(f in path for f in forbidden) for path in paths)
        sessions = ["/".join(path.split("/")[:3]) for path in paths if path.startswith("session/")]
        rows.append(
            {
                "paths": paths,
                "relevant": relevant,
                "duplicate_sessions": len(sessions) - len(set(sessions)),
                "forbidden_hits": forbidden_hits,
            }
        )
    flags = [flag for row in rows for flag in row["relevant"]]
    return {
        "samples": rows,
        "total_results": len(flags),
        "relevant_results": sum(flags),
        "relevant_ratio": round(sum(flags) / len(flags), 4) if flags else 0.0,
        "prompts_with_relevant": sum(any(row["relevant"]) for row in rows),
        "duplicate_sessions": sum(row["duplicate_sessions"] for row in rows),
        "forbidden_hits": sum(row["forbidden_hits"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-relevant-ratio", type=float, default=0.5)
    parser.add_argument("--max-duplicate-sessions", type=int, default=0)
    parser.add_argument("--max-forbidden-hits", type=int, default=0)
    parser.add_argument(
        "fixture",
        nargs="?",
        type=Path,
        default=Path(__file__).parents[1] / "tests/fixtures/reme_recall_quality.json",
    )
    args = parser.parse_args()
    samples = json.loads(args.fixture.read_text(encoding="utf-8"))["prompts"]
    hook = Path(__file__).with_name("reme_recall_hook.py")
    cwd_by_prompt = {s["prompt"]: s.get("cwd") for s in samples}

    def run(prompt):
        body = {"prompt": prompt}
        if cwd_by_prompt.get(prompt):
            body["cwd"] = cwd_by_prompt[prompt]
        proc = subprocess.run(
            [sys.executable, str(hook)],
            input=json.dumps(body, ensure_ascii=False).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        payload = json.loads(proc.stdout or b"{}")
        return payload.get("hookSpecificOutput", {}).get("additionalContext", "")

    report = evaluate(samples, run)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if (
        report["relevant_ratio"] < args.min_relevant_ratio
        or report["duplicate_sessions"] > args.max_duplicate_sessions
        or report["forbidden_hits"] > args.max_forbidden_hits
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
