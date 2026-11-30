"""Build the training dataset locally from annotated prompt-router conversations, as training/prompt-router.yaml says.

Reads the conversations' spans with their annotation state, through the CLI, keeps the reply spans
the config selects, takes each target from the first source that yields a valid one, and writes
`{"messages": [system, user, assistant]}` rows: the shape the platform-free train.jsonl has.

  uv run python -m lib.build_dataset out/batches/*.jsonl
  uv run python -m lib.build_dataset --spans spans.jsonl   # an export already on disk
"""

import argparse
import hashlib
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from .training_format import dpo, example, sft
from .config import (
    attr,
    ROOT, cli, conversation_id, is_chat, load_config, read_jsonl,
    reply_text, router_target, system_prompt, to_text, user_text,
)

OUT = "training/out"
SPLIT_SEED = 7  # train/validation split by conversation, reproducible


def export_spans(manifests: list[Path]) -> list[dict]:
    ids = sorted({row["task_id"] for manifest in manifests for row in read_jsonl(manifest.read_text())})
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as ids_file:
        ids_file.write("\n".join(ids) + "\n")
        ids_file.flush()
        return read_jsonl(cli("conversations", "export", "--ids-file", ids_file.name, "--include", "annotations", "--include", "comments"))


def target_for(span: dict, labels: set[str]) -> dict | None:
    """The spec's target script on the span's labels and reply: {"reply", "rejected"?}, or None."""
    return router_target.target(labels, reply_text(span))


def split_of(conversation: str, split: dict) -> str:
    digest = hashlib.sha256(f"{split['seed']}:{conversation}".encode()).digest()
    return "train" if int.from_bytes(digest[:8]) / 2**64 < split["train"] else "validation"


def held_out_prompts(config: dict) -> set[str]:
    path = config["select"].get("holdout")
    if not path or not (ROOT / path).exists():
        return set()
    return {row["input"]["prompt"] for row in read_jsonl((ROOT / path).read_text())}


def held_out_lines(config: dict) -> list[dict]:
    """The eval suite's held-out prompts with their labels, as training-format lines, for batch sampling."""
    path = config["select"].get("holdout")
    if not path or not (ROOT / path).exists():
        return []
    system = system_prompt(config)
    return [
        example(system, row["input"]["prompt"], to_text(row["expected"], config), {"source": {"case": row["case"]}, "split": "holdout"})
        for row in read_jsonl((ROOT / path).read_text())
    ]


def build(spans: list[dict], config: dict) -> tuple[dict[str, list[dict]], Counter]:
    system = system_prompt(config)
    held_out = held_out_prompts(config)
    select = config["select"]
    stats: Counter = Counter()
    latest: dict[str, tuple[str, dict]] = {}
    rows: dict[str, list[dict]] = {"examples": [], "train": [], "validation": [], "preference": []}

    for span in sorted(spans, key=lambda span: span.get("start_time", "")):
        annotation = span.get("annotation")
        if not is_chat(span) or not annotation:
            continue
        labels = set(annotation.get("labels", []))
        stats.update(f"label:{label}" for label in labels)
        if not labels & set(select["include"]) or labels & set(select["exclude"]):
            stats["skipped:not selected"] += 1
            continue
        prompt = user_text(span)
        if prompt in held_out:
            stats["skipped:held out for evals"] += 1
            continue
        target = target_for(span, labels)
        if prompt is None or target is None:
            stats[f"skipped:no {'prompt' if prompt is None else 'target'}"] += 1
            continue
        stats["target:" + ("corrected" if "rejected" in target else "as replied")] += 1
        # One row per prompt: the latest annotated reply wins.
        latest[prompt] = (conversation_id(span) or span["trace_id"], {"span": span, "target": target, "labels": sorted(labels)})

    split = {"train": 1 - config["train"].get("validation_fraction", 0.1), "seed": SPLIT_SEED}
    for prompt, (conversation, item) in latest.items():
        span = item["span"]
        line = example(
            system,
            prompt,
            item["target"]["reply"],
            {
                "source": {"conversation_id": conversation, "trace_id": span["trace_id"], "span_id": span["span_id"]},
                "labels": item["labels"],
                "model": attr(span, "gen_ai", "request", "model"),
                "split": split_of(conversation, split),
            },
            rejected=item["target"].get("rejected"),
        )
        rows["examples"].append(line)
        rows[line["metadata"]["split"]].append(sft(line))
        if "rejected" in line:
            rows["preference"].append(dpo(line))
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifests", nargs="*", type=Path)
    parser.add_argument("--spans", type=Path, help="A conversations export with --include annotations, instead of the CLI")
    parser.add_argument("--config", type=Path, default=ROOT / "training/prompt-router.yaml")
    args = parser.parse_args()
    config = load_config(args.config)

    spans = read_jsonl(args.spans.read_text()) if args.spans else export_spans(args.manifests)
    rows, stats = build(spans, config)
    out = ROOT / OUT
    out.mkdir(parents=True, exist_ok=True)
    for name, items in rows.items():
        random.Random(SPLIT_SEED).shuffle(items)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items))
        stats[f"rows:{name}"] = len(items)
    holdout = held_out_lines(config)
    (out / "holdout.jsonl").write_text("".join(json.dumps(sft(line), ensure_ascii=False) + "\n" for line in holdout))
    stats["rows:holdout"] = len(holdout)
    (out / "stats.json").write_text(json.dumps(dict(sorted(stats.items())), indent=2) + "\n")
    print(json.dumps(dict(sorted(stats.items())), indent=2))


if __name__ == "__main__":
    main()
