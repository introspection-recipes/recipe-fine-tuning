"""What each cookbook provider implements for training/sft-cookbook/train.py."""

from typing import Protocol

from lib.models import ModelProfile
from lib.runs import Files


class Provider(Protocol):
    def check_dependencies(self) -> None:
        """Import the provider's cookbook; raises ImportError when its extra is not installed."""

    def refs(self, profile: ModelProfile, training_id: str) -> dict:
        """Where the training id appears on the provider's side, known before the run starts."""

    def prepare(self, profile: ModelProfile, hp: dict, files: Files) -> dict:
        """Render the rows locally the way training will, and report lengths. Free."""

    def launch(self, profile: ModelProfile, hp: dict, files: Files, training_id: str, settings: dict) -> dict:
        """Train and export the model. Billable. Returns the ids to record."""

    def cleanup(self, profile: ModelProfile, training_id: str, settings: dict) -> None:
        """Delete what launch created on the provider's side."""
