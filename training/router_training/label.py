"""Annotate each sent task's reply with the CLI: a verdict label plus the field labels of the right answer.

A prompt with an expected answer is checked against it: `router-correct` or `router-wrong`, plus the
field labels of the expected answer and a comment naming the fields that differ. A prompt without
one gets `router-needs-review`, for a person to set the field labels and `router-corrected`.

  uv run python -m router_training.label --create-tags            # once per project
  uv run python -m router_training.label out/batches/<batch>.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

from .config import (
    ROOT, cli, field_labels, is_chat, load_config, parse_reply, read_jsonl, reply_text, to_text,
)

VERDICT_COLORS = {"correct": "#16a34a", "wrong": "#dc2626", "needs_review": "#f59e0b", "corrected": "#2563eb"}
FIELD_COLOR = "#6366f1"


def reply_span(task_id: str, wait_seconds: int) -> dict | None:
    """The conversation's last chat span with a reply, waiting for ingest."""
    deadline = time.monotonic() + wait_seconds
    while True:
        spans = [span for span in read_jsonl(cli("conversations", "export", task_id)) if is_chat(span) and reply_text(span)]
        if spans:
            return max(spans, key=lambda span: span["start_time"])
        if time.monotonic() >= deadline:
            return None
        time.sleep(5)


def decide(row: dict, reply: dict | None, config: dict) -> tuple[list[str], str]:
    verdicts = config["verdicts"]
    expected = row.get("expected")
    got = to_text(reply, config) if reply else "not a valid routing object"
    if expected is None:
        return [verdicts["needs_review"]], f"reply: {got}"
    labels = field_labels(expected, config)
    if reply == expected:
        return [verdicts["correct"], *labels], f"matches expected: {to_text(expected, config)}"
    differs = [key for key in config["schema"] if reply is None or reply[key] != expected[key]]
    return [verdicts["wrong"], *labels], f"expected: {to_text(expected, config)}\ngot: {got}\ndiffers: {', '.join(differs)}"


def create_tags(config: dict) -> None:
    descriptions = {
        "correct": "The router's reply matches the expected classification",
        "wrong": "The router's reply differs from the expected classification; the field labels hold the right one",
        "needs_review": "A router reply nobody has checked yet",
        "corrected": "A person set this reply's field labels by hand",
    }
    tags = [(name, VERDICT_COLORS[key], descriptions[key]) for key, name in config["verdicts"].items()]
    for field, mapping in config["fields"].items():
        tags += [(label, FIELD_COLOR, f"Target {field} = {json.dumps(value)}") for label, value in mapping.items()]
    for name, color, description in tags:
        try:
            cli("tags", "create", "annotation", name, "--color", color, "--description", description)
            print(f"created {name}")
        except RuntimeError as error:
            print(f"skipped {name}: {error}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifests", nargs="*", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "training/prompt-router.yaml")
    parser.add_argument("--wait", type=int, default=180, help="Seconds to wait for each reply to be ingested")
    parser.add_argument("--create-tags", action="store_true", help="Add the verdict and field labels to the project's catalogue")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)

    if args.create_tags:
        create_tags(config)
    tally: dict[str, int] = {}
    for manifest in args.manifests:
        for row in read_jsonl(manifest.read_text()):
            span = reply_span(row["task_id"], args.wait)
            if span is None:
                print(f"{row['task_id']}: no reply yet, skipped", file=sys.stderr)
                continue
            labels, comment = decide(row, parse_reply(reply_text(span), config), config)
            command = ["annotations", "create", "--trace-id", span["trace_id"], "--span-id", span["span_id"], "--comment", comment]
            for label in labels:
                command += ["--label", label]
            if args.dry_run:
                print(json.dumps({"task_id": row["task_id"], "labels": labels, "comment": comment}))
            else:
                cli(*command)
            tally[labels[0]] = tally.get(labels[0], 0) + 1
    print(json.dumps(tally))


if __name__ == "__main__":
    main()
