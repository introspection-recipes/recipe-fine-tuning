"""The prompt router's training target: labels on a reply's span, turned into the reply to train on.

`training/prompt-router.yaml` names this file as its `target.script` (docs/TRAINING.md §2). The
training sandbox calls `target(labels, reply)` for each selected span; the local data tools in
`training/lib/` use the same definitions. It needs only the standard library.

A reviewer labels a span with a verdict and, when the reply is wrong, the field labels of the right
answer (`complexity-3`, `needs-code`, ...). The target is the routing object those labels spell
out, or the reply itself when it is marked correct, with `route` made consistent with the other
fields.
"""

import json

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
