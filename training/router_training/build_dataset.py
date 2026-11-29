"""Build the training dataset from annotated prompt-router conversations, as training/prompt-router.yaml says.

Reads the conversations' spans with their annotation state, through the CLI, keeps the reply spans
the config selects, takes each target from the first source that yields a valid one, and writes
`{"messages": [system, user, assistant]}` rows: the shape the platform-free train.jsonl has.

  uv run python -m router_training.build_dataset out/batches/*.jsonl
  uv run python -m router_training.build_dataset --spans spans.jsonl   # an export already on disk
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
    ROOT, apply_derivation, cli, conversation_id, is_chat, load_config, parse_reply, read_jsonl,
    reply_text, system_prompt, target_from_labels, to_text, user_text,
)


def export_spans(manifests: list[Path]) -> list[dict]:
    ids = sorted({row["task_id"] for manifest in manifests for row in read_jsonl(manifest.read_text())})
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as ids_file:
        ids_file.write("\n".join(ids) + "\n")
        ids_file.flush()
        return read_jsonl(cli("conversations", "export", "--ids-file", ids_file.name, "--include", "annotations", "--include", "comments"))


def target_for(span: dict, labels: set[str], config: dict) -> tuple[dict | None, str]:
    reply = parse_reply(reply_text(span), config)
    for source in config["select"]["target_from"]:
        if source == "field_labels":
            target = target_from_labels(labels, config)
        elif source == "reply_if_correct":
            target = reply if config["verdicts"]["correct"] in labels else None
        else:
            raise ValueError(f"unknown target source {source!r}")
        if target is not None:
            return apply_derivation(target, config), source
    return None, "none"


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
        target, source = target_for(span, labels, config)
        if prompt is None or target is None:
            stats[f"skipped:no {'prompt' if prompt is None else 'target'}"] += 1
            continue
        stats[f"target:{source}"] += 1
        # One row per prompt: the latest annotated reply wins.
        latest[prompt] = (conversation_id(span) or span["trace_id"], {"span": span, "target": target, "labels": sorted(labels), "source": source})

    for prompt, (conversation, item) in latest.items():
        span = item["span"]
        split = split_of(conversation, config["output"]["split"])
        reply = reply_text(span)
        wrong = reply is not None and parse_reply(reply, config) != item["target"]
        line = example(
            system,
            prompt,
            to_text(item["target"], config),
            {
                "source": {"conversation_id": conversation, "trace_id": span["trace_id"], "span_id": span["span_id"]},
                "labels": item["labels"],
                "model": attr(span, "gen_ai", "request", "model"),
                "target": item["source"],
                "split": split,
            },
            rejected=reply if wrong and config["output"].get("preference_pairs") else None,
        )
        rows["examples"].append(line)
        rows[split].append(sft(line))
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
    out = ROOT / config["output"]["dir"]
    out.mkdir(parents=True, exist_ok=True)
    for name, items in rows.items():
        if name == "preference" and not config["output"].get("preference_pairs"):
            continue
        random.Random(config["output"]["split"]["seed"]).shuffle(items)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items))
        stats[f"rows:{name}"] = len(items)
    holdout = held_out_lines(config)
    (out / "holdout.jsonl").write_text("".join(json.dumps(sft(line), ensure_ascii=False) + "\n" for line in holdout))
    stats["rows:holdout"] = len(holdout)
    (out / "stats.json").write_text(json.dumps(dict(sorted(stats.items())), indent=2) + "\n")
    print(json.dumps(dict(sorted(stats.items())), indent=2))


if __name__ == "__main__":
    main()
