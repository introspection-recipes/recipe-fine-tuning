"""Shared logic for the prompt-router dataset scripts: the config, the target schema and the span shape."""

import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def agent_definition(name: str) -> dict:
    """The Recipe agent the spec names, found by its `name` among agents/*.yaml."""
    matches = [agent for path in sorted((ROOT / "agents").glob("*.yaml")) if (agent := yaml.safe_load(path.read_text())).get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"the spec names agent {name!r}; agents/*.yaml has {len(matches)} with that name")
    return matches[0]


def system_prompt(config: dict) -> str:
    return agent_definition(config["agent"])["system_instructions"]["content"].rstrip("\n")


def is_valid(target: dict, config: dict) -> bool:
    schema = config["schema"]
    if list(target) != list(schema):
        return False
    for key, spec in schema.items():
        value = target[key]
        if spec["type"] == "boolean" and not isinstance(value, bool):
            return False
        if spec["type"] == "integer" and (isinstance(value, bool) or value not in spec["values"]):
            return False
        if spec["type"] == "enum" and value not in spec["values"]:
            return False
    return True


def parse_reply(text: str | None, config: dict) -> dict | None:
    """The reply as a target, or None when it is not exactly one valid routing object."""
    if not text:
        return None
    try:
        value = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) and is_valid(value, config) else None


def derived_route(target: dict, config: dict) -> str:
    rule = config["derive"]["route"]
    small = all(
        target[key] in expected if isinstance(expected, list) else target[key] == expected
        for key, expected in rule["when"].items()
    )
    return rule["then"] if small else rule["else"]


def apply_derivation(target: dict, config: dict) -> dict | None:
    """The target with its route made consistent, or None when the config says to drop a mismatch."""
    route = derived_route(target, config)
    if target["route"] == route:
        return target
    if config["derive"]["route"]["on_mismatch"] == "drop":
        return None
    return {**target, "route": route}


def to_text(target: dict, config: dict) -> str:
    return json.dumps({key: target[key] for key in config["schema"]})


def field_labels(target: dict, config: dict) -> list[str]:
    """The field labels that encode a target: the inverse of target_from_labels."""
    labels = []
    for field, mapping in config["fields"].items():
        labels += [label for label, value in mapping.items() if target[field] == value]
    return labels


def target_from_labels(labels: set[str], config: dict) -> dict | None:
    """A target assembled from field labels, or None when the set is incomplete or contradictory."""
    target = {}
    for field, spec in config["schema"].items():
        values = {value for label, value in config["fields"][field].items() if label in labels}
        if len(values) > 1:
            return None
        if values:
            target[field] = values.pop()
        elif spec["type"] == "boolean":
            target[field] = False
    if "complexity" not in target:
        return None
    if "route" not in target:
        target["route"] = derived_route(target, config)
    target = {key: target[key] for key in config["schema"]}
    return target if is_valid(target, config) else None


def attr(span: dict, *path: str):
    node = span.get("attributes", {})
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def text_of(messages: list | None, role: str, last: bool) -> str | None:
    picked = [message for message in messages or [] if message.get("role") == role]
    if not picked:
        return None
    message = picked[-1] if last else picked[0]
    parts = [part.get("content", "") for part in message.get("parts", []) if part.get("type") == "text"]
    return "".join(parts) or None


def is_chat(span: dict) -> bool:
    return attr(span, "gen_ai", "operation", "name") == "chat"


def user_text(span: dict) -> str | None:
    return text_of(attr(span, "gen_ai", "input", "messages"), "user", last=True)


def reply_text(span: dict) -> str | None:
    return text_of(attr(span, "gen_ai", "output", "messages"), "assistant", last=True)


def conversation_id(span: dict) -> str | None:
    return attr(span, "gen_ai", "conversation", "id")


def cli(*args: str) -> str:
    """Run the introspection CLI and return its stdout; a non-zero exit raises with its stderr."""
    result = subprocess.run(["introspection", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"introspection {' '.join(args[:3])} failed: {result.stderr.strip()}")
    return result.stdout


def read_jsonl(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]
