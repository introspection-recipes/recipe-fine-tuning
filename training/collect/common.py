"""What send.py and label.py share: the introspection CLI and the span shape its exports use."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def cli(*args: str) -> str:
    """Run the introspection CLI and return its stdout; a non-zero exit raises with its stderr."""
    result = subprocess.run(["introspection", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"introspection {' '.join(args[:3])} failed: {result.stderr.strip()}")
    return result.stdout


def read_jsonl(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def is_chat(span: dict) -> bool:
    return ((span.get("attributes") or {}).get("gen_ai") or {}).get("operation", {}).get("name") == "chat"


def reply_text(span: dict) -> str | None:
    """The span's last assistant reply, as text."""
    gen_ai = (span.get("attributes") or {}).get("gen_ai") or {}
    replies = [m for m in (gen_ai.get("output") or {}).get("messages") or [] if m.get("role") == "assistant"]
    if not replies:
        return None
    return "".join(p.get("content", "") for p in replies[-1].get("parts", []) if p.get("type") == "text") or None
