"""Label the prompt-router dataset's rows for `introspection conversations import`.

Each row of Fireworks' prompt-router onboarding dataset is the router's system prompt, a user
prompt and the right JSON answer. This adds the annotation an import writes on the answer:
`router-correct` and the field labels that spell it out (`complexity-3`, `needs-math`,
`route-big`, ...), from `router_target`, so the imported conversations are the Recipe's
datasets as if a person had checked every reply. Downloads the dataset when it is missing.

  uv run python -m collect.seed                     # ../train.jsonl -> ../train.labelled.jsonl
  uv run python -m collect.seed --data ../train.jsonl --out ../train.labelled.jsonl
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import router_target

DATASET_URL = "https://storage.googleapis.com/fireworks-onboarding-datasets/v1/prompt-router/train.jsonl"
ROOT = Path(__file__).resolve().parents[2]


def label_row(row: dict) -> dict | None:
    """The row with its answer's labels, or None when its answer is not one valid routing object."""
    messages = row.get("messages") or []
    answer = router_target.parse_reply(messages[-1].get("content") if messages else None)
    if answer is None:
        return None
    labels = [router_target.VERDICTS["correct"], *router_target.field_labels(answer)]
    return {**row, "metadata": {**(row.get("metadata") or {}), "labels": labels}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "train.jsonl", help="The dataset; downloaded when missing")
    parser.add_argument("--out", type=Path, default=ROOT / "train.labelled.jsonl", help="The file to import")
    args = parser.parse_args()

    if not args.data.exists():
        print(f"downloading {DATASET_URL} to {args.data}", file=sys.stderr)
        urllib.request.urlretrieve(DATASET_URL, args.data)
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    labelled = [label_row(row) for row in rows]
    kept = [row for row in labelled if row is not None]
    args.out.write_text("".join(json.dumps(row) + "\n" for row in kept))
    print(f"{len(kept)} rows labelled to {args.out}; {len(rows) - len(kept)} without a valid answer left out")


if __name__ == "__main__":
    main()
