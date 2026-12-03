"""Preference pairs for training/prompt-router-dpo.yaml, as `introspection.training/v1` rows.

A pair row's `messages` end in the preferred reply and its `rejected` holds the other, the one
reply a DPO training compares against it.

From reviewed conversations (the path for real data): export the spans a reviewer marked wrong,
then build each pair with `router.target`, the reply the field labels spell out against the reply
the model gave. A span whose reply already matches its labels makes no pair.

  introspection annotations export --label router-wrong --label router-corrected \\
    --output-file reviewed.jsonl
  python3 training/pairs.py reviewed.jsonl --out pairs.jsonl

From the imported dataset (`--synthetic`, to try the pipeline before anyone has reviewed a
reply): the dataset's answers are all correct, so each rejected reply is made by flipping its
route, which no longer follows its fields. Those pairs teach the route rule only; train on
reviewed pairs for a model worth serving.

  python3 training/pairs.py train.labelled.jsonl --synthetic --out pairs.jsonl

It needs only the standard library.
"""

import argparse
import json
import sys
from pathlib import Path

import router


def reply_of(row: dict) -> str | None:
    """The row's last trainable reply, else its last assistant reply, as text."""
    assistants = [m for m in row.get("messages") or [] if m.get("role") == "assistant"]
    trainable = [m for m in assistants if m.get("trainable")]
    message = (trainable or assistants or [None])[-1]
    if message is None:
        return None
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else None


def history_of(row: dict) -> list[dict]:
    """Every message before the reply, untrained."""
    messages = row.get("messages") or []
    last = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=len(messages))
    return [{**m, "trainable": False} for m in messages[:last]]


def pair(row: dict, preferred: str, rejected: str) -> dict:
    out = {
        "messages": [*history_of(row), {"role": "assistant", "content": preferred, "trainable": True}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }
    if row.get("tools"):
        out["tools"] = row["tools"]
    if row.get("metadata"):
        out["metadata"] = row["metadata"]
    return out


def reviewed_pair(row: dict) -> dict | None:
    """A pair from a reviewed span: its labels' target against its own reply, or None."""
    labels = set((row.get("metadata") or {}).get("labels") or [])
    built = router.target(labels, reply_of(row))
    if built is None or "rejected" not in built:
        return None
    return pair(row, built["reply"], built["rejected"])


def synthetic_pair(row: dict) -> dict | None:
    """A pair from a correct answer: the answer against the same object with its route flipped."""
    value = router.parse_reply(reply_of(row))
    if value is None:
        return None
    flipped = {**value, "route": "big model" if value["route"] == "small model" else "small model"}
    return pair(row, router.to_text(value), router.to_text(flipped))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build preference pairs for prompt-router-dpo.yaml.")
    parser.add_argument("rows", type=Path, help="An annotation export, or the labelled import file with --synthetic")
    parser.add_argument("--out", type=Path, default=Path("pairs.jsonl"), help="The pairs file to train on")
    parser.add_argument("--synthetic", action="store_true", help="Flip each correct answer's route to make its pair")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    build = synthetic_pair if args.synthetic else reviewed_pair
    pairs = [built for built in (build(row) for row in rows) if built is not None]
    if not pairs:
        sys.exit(f"no pairs in {args.rows}: " + ("no row holds a valid answer" if args.synthetic else "no reviewed reply differs from its labels"))
    args.out.write_text("".join(json.dumps(row) + "\n" for row in pairs))
    print(f"{len(pairs)} pairs written to {args.out}; {len(rows) - len(pairs)} rows made none")


if __name__ == "__main__":
    main()
