"""What every training provider implements, and the helpers they share."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from ..models import ModelProfile

METADATA_KEY = "introspection_training_id"


@dataclass
class Sampler:
    """Renders prompts, samples at temperature 0 and turns a reply's tokens back into text."""

    renderer: Any
    sample: Callable[[Any, int], Any]  # (prompt, max_tokens) -> a future with .result()
    close: Callable[[], None]
    text_of: Callable[[Any], str]

    def parse(self, tokens: list[int]) -> tuple[str, bool]:
        """The reply text, and whether it ended cleanly at a stop sequence."""
        message, termination = self.renderer.parse_response(tokens)
        return self.text_of(message), is_clean(termination)


@dataclass
class Files:
    train: Path
    validation: Path | None


class Provider(Protocol):
    def check_dependencies(self) -> None:
        """Import the provider's SDK; raises ImportError when its extra is not installed."""

    def refs(self, profile: ModelProfile, training_id: str) -> dict:
        """Where the training id appears on the provider's side, known before the run starts."""

    def prepare(self, profile: ModelProfile, hp: dict, files: Files) -> dict:
        """Render the rows locally the way training will, and report lengths. Free."""

    def launch(self, profile: ModelProfile, hp: dict, files: Files, training_id: str, settings: dict) -> dict:
        """Train and export the model. Billable. Returns the ids to record."""

    def cleanup(self, profile: ModelProfile, training_id: str, settings: dict) -> None:
        """Delete what launch created on the provider's side."""

    def sampler(self, profile: ModelProfile, model: str | None, hp: dict, settings: dict, metadata: dict) -> Sampler:
        """A sampler over the trained model, or over the base model when `model` is None."""


def is_clean(termination) -> bool:
    """Renderers report termination as a ParseTermination (Muse Glimmer) or a bool (GLM, Tinker's)."""
    return termination if isinstance(termination, bool) else bool(termination.is_clean)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def train_on_what(rows: list[dict]) -> str:
    """`customized` for rows in the Introspection format (`trainable` on every message), else the last assistant turn."""
    flagged = [all("trainable" in message for message in row["messages"]) for row in rows]
    if all(flagged):
        return "customized"
    if not any(flagged):
        return "last_assistant_turn"
    raise SystemExit("some rows carry `trainable` flags and some do not; build the file with one format")


def without_flags(messages: list[dict]) -> list[dict]:
    return [{key: value for key, value in message.items() if key != "trainable"} for message in messages]


def length_report(lengths: list[int], trained: list[int], max_seq_len: int | None, epochs: int) -> dict:
    oversized = [index for index, length in enumerate(lengths) if max_seq_len and length > max_seq_len]
    return {
        "rows": len(lengths),
        "tokens_min_max": [min(lengths), max(lengths)] if lengths else None,
        "tokens_per_epoch": sum(lengths),
        "trainer_tokens": sum(lengths) * epochs,
        "trained_tokens_min_max": [min(trained), max(trained)] if trained else None,
        "rows_with_no_trained_tokens": sum(1 for count in trained if not count),
        "max_seq_len": max_seq_len,
        "oversized_rows": oversized[:20],
        "fits": not oversized,
    }
