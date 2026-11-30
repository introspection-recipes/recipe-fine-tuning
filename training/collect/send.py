"""Send prompts to the prompt-router runtime, one task each, and keep a local manifest of what was sent.

The expected answer, when the input has one, stays in the local manifest and never goes into the
task: anything in a task's metadata is readable inside the sandbox.

  curl -sSL -o ../train.jsonl https://storage.googleapis.com/fireworks-onboarding-datasets/v1/prompt-router/train.jsonl   # the prompt-router dataset, once
  uv run python -m collect.send --data ../train.jsonl --runtime prompt-router -e development --limit 20
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

from router_target import parse_reply

from .common import ROOT, cli


def rows(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "messages" in row:
            prompt = next(m["content"] for m in row["messages"] if m["role"] == "user")
            answer = next((m["content"] for m in row["messages"] if m["role"] == "assistant"), None)
            out.append({"prompt": prompt, "expected": parse_reply(answer)})
        else:
            out.append({"prompt": row["prompt"], "expected": row.get("expected")})
    return out


def task_id(created: dict) -> str:
    for candidate in (created.get("id"), (created.get("task") or {}).get("id"), created.get("task_id")):
        if candidate:
            return candidate
    raise ValueError(f"no task id in the CLI's output: {sorted(created)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="JSONL: {'messages': [...]} rows or {'prompt', 'expected'?}")
    parser.add_argument("--runtime", "-r", required=True)
    parser.add_argument("--environment", "-e", default="development")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch", default=time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    selected = rows(args.data)
    random.Random(args.seed).shuffle(selected)
    selected = selected[: args.limit]

    manifest = ROOT / "training/out/batches" / f"{args.batch}.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("a") as sink:
        for index, row in enumerate(selected):
            command = [
                "tasks", "create",
                "--runtime", args.runtime,
                "--environment", args.environment,
                "--prompt", row["prompt"],
                "--tag", f"batch:{args.batch}",
                "--metadata", json.dumps({"router_batch": args.batch, "router_row": index}),
                "-o", "json",
            ]
            if args.dry_run:
                print("introspection", " ".join(json.dumps(part) if " " in part else part for part in command))
                continue
            created = json.loads(cli(*command))
            sink.write(json.dumps({"task_id": task_id(created), "batch": args.batch, **row}) + "\n")
            sink.flush()
            print(f"[{index + 1}/{len(selected)}] {task_id(created)}", file=sys.stderr)
    if not args.dry_run:
        print(manifest)


if __name__ == "__main__":
    main()
