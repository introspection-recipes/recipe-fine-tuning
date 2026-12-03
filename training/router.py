"""The prompt router's training code: the reply to train on, built from a span's labels, and the
dataset's import file.

`training/prompt-router-sft.yaml` and `training/prompt-router-dpo.yaml` name this file as their
`target.script`: the training calls `target(labels, reply)` for each selected span. Run as a script, it downloads Fireworks'
prompt-router dataset and labels each answer as a person checking it would (`router-correct`
and the field labels that spell it out), for `introspection conversations import`. A row whose
prompt is a held-out case (`evals/vitest/route-held-out.eval.jsonl`) is left out, so the training
never sees what the comparison scores. It needs only the standard library. From the repository's root:

  python3 training/router.py                                  # train.jsonl -> train.labelled.jsonl
  python3 training/router.py --data train.jsonl --out train.labelled.jsonl

A reviewer labels a span with a verdict and, when the reply is wrong, the field labels of the right
answer (`complexity-3`, `needs-code`, ...). The target is the routing object those labels spell
out, or the reply itself when it is marked correct, with `route` made consistent with the other
fields.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

# The object the model answers with, in the order it writes the keys.
SCHEMA = {
    "complexity": {"type": "integer", "values": [1, 2, 3, 4, 5]},
    "math": {"type": "boolean"},
    "code": {"type": "boolean"},
    "reasoning": {"type": "boolean"},
    "route": {"type": "enum", "values": ["small model", "big model"]},
}

# `route` follows from the other fields: small only for a simple prompt with no math or code.
ROUTE_SMALL_WHEN = {"complexity": [1, 2], "math": False, "code": False}

# Labels on a reply's chat span.
VERDICTS = {
    "correct": "router-correct",  # the reply is the target as written
    "wrong": "router-wrong",  # the reply is wrong; the field labels say what it should be
    "needs_review": "router-needs-review",  # nobody has checked it yet
    "corrected": "router-corrected",  # a person set the field labels by hand
}

# Field labels: each sets one field of the target. A boolean field is false when its label is
# absent, but only on a span that also carries a complexity label (a complete set).
FIELDS = {
    "complexity": {f"complexity-{n}": n for n in range(1, 6)},
    "math": {"needs-math": True},
    "code": {"needs-code": True},
    "reasoning": {"needs-reasoning": True},
    "route": {"route-small": "small model", "route-big": "big model"},
}


def is_valid(value: dict) -> bool:
    if list(value) != list(SCHEMA):
        return False
    for key, spec in SCHEMA.items():
        item = value[key]
        if spec["type"] == "boolean" and not isinstance(item, bool):
            return False
        if spec["type"] in ("integer", "enum") and (isinstance(item, bool) or item not in spec["values"]):
            return False
    return True


def parse_reply(text: str | None) -> dict | None:
    """The reply as a routing object, or None when it is not exactly one valid object."""
    try:
        value = json.loads((text or "").strip())
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) and is_valid(value) else None


def derived_route(value: dict) -> str:
    small = all(
        value[key] in expected if isinstance(expected, list) else value[key] == expected
        for key, expected in ROUTE_SMALL_WHEN.items()
    )
    return "small model" if small else "big model"


def from_labels(labels: set[str]) -> dict | None:
    """The routing object the field labels spell out, or None when they are incomplete or contradictory."""
    value = {}
    for field, spec in SCHEMA.items():
        found = {v for label, v in FIELDS[field].items() if label in labels}
        if len(found) > 1:
            return None
        if found:
            value[field] = found.pop()
        elif spec["type"] == "boolean":
            value[field] = False
    if "complexity" not in value:
        return None
    value.setdefault("route", derived_route(value))
    value = {key: value[key] for key in SCHEMA}
    return value if is_valid(value) else None


def field_labels(value: dict) -> list[str]:
    """The field labels that spell out `value`: the inverse of `from_labels`."""
    return [label for field, mapping in FIELDS.items() for label, v in mapping.items() if value[field] == v]


def to_text(value: dict) -> str:
    return json.dumps({key: value[key] for key in SCHEMA})


def target(labels: set[str], reply: str | None) -> dict | None:
    """The reply to train on, and the reply to train away from when it was wrong; None drops the example.

    Field labels win; a reply marked correct is its own target. `route` is made consistent with
    the other fields.
    """
    value = from_labels(labels) or (parse_reply(reply) if VERDICTS["correct"] in labels else None)
    if value is None:
        return None
    value = {**value, "route": derived_route(value)}
    result = {"reply": to_text(value)}
    if parse_reply(reply) != value and reply is not None:
        result["rejected"] = reply
    return result


# The dataset's import file.

DATASET_URL = "https://storage.googleapis.com/fireworks-onboarding-datasets/v1/prompt-router/train.jsonl"
ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = ROOT / "evals" / "vitest" / "route-held-out.eval.jsonl"


def prompt_of(row: dict) -> str | None:
    """The row's last user prompt, as a held-out case's `input.prompt` holds it."""
    users = [m for m in row.get("messages") or [] if m.get("role") == "user"]
    content = users[-1].get("content") if users else None
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content.strip() if isinstance(content, str) else None


def held_out_prompts(path: Path = HOLDOUT) -> set[str]:
    if not path.exists():
        return set()
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {case["input"]["prompt"].strip() for case in cases if case.get("input", {}).get("prompt")}


def label_row(row: dict) -> dict | None:
    """The row with its answer's labels, or None when its answer is not one valid routing object."""
    messages = row.get("messages") or []
    answer = parse_reply(messages[-1].get("content") if messages else None)
    if answer is None:
        return None
    labels = [VERDICTS["correct"], *field_labels(answer)]
    return {**row, "metadata": {**(row.get("metadata") or {}), "labels": labels}}


def seed() -> None:
    parser = argparse.ArgumentParser(
        description="Label the prompt-router dataset for `introspection conversations import`."
    )
    parser.add_argument("--data", type=Path, default=ROOT / "train.jsonl", help="The dataset; downloaded when missing")
    parser.add_argument("--out", type=Path, default=ROOT / "train.labelled.jsonl", help="The file to import")
    args = parser.parse_args()

    if not args.data.exists():
        print(f"downloading {DATASET_URL} to {args.data}", file=sys.stderr)
        urllib.request.urlretrieve(DATASET_URL, args.data)
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    held_out = held_out_prompts()
    training = [row for row in rows if prompt_of(row) not in held_out]
    labelled = [label_row(row) for row in training]
    kept = [row for row in labelled if row is not None]
    args.out.write_text("".join(json.dumps(row) + "\n" for row in kept))
    print(
        f"{len(kept)} rows labelled to {args.out}; {len(rows) - len(training)} held-out prompts and "
        f"{len(training) - len(kept)} without a valid answer left out"
    )


if __name__ == "__main__":
    seed()
