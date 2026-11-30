"""What every training option shares: the training id, the run record, the dataset files.

Every run has one training id, which also names the run on the provider's side
(docs/TRAINING.md §Correlation); training/out/runs/<id>.json records the profile,
the dataset's checksum and the provider's ids against it.
"""

import hashlib
import json
import secrets
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from .config import ROOT
from .models import ModelProfile

METADATA_KEY = "introspection_training_id"


@dataclass
class Files:
    train: Path
    validation: Path | None


def files(config: dict) -> Files:
    train = config["train"]
    validation = ROOT / train["validation_file"] if train.get("validation_file") else None
    return Files(train=ROOT / train["file"], validation=validation if validation and validation.exists() else None)


def new_training_id() -> str:
    """A UUIDv7 (RFC 9562): 48 bits of Unix milliseconds, then random bits."""
    value = (time.time_ns() // 1_000_000) << 80 | secrets.randbits(80)
    value = (value & ~(0xF << 76)) | (0x7 << 76)
    value = (value & ~(0x3 << 62)) | (0x2 << 62)
    return str(uuid.UUID(int=value))


def record_path(training_id: str) -> Path:
    return ROOT / "training/out/runs" / f"{training_id}.json"


def write_record(training_id: str, option: str, profile: ModelProfile, hp: dict, file: Path, **external) -> Path:
    """Creates or extends training/out/runs/<id>.json; refuses an id prepared for another option or model."""
    path = record_path(training_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(path.read_text()) if path.exists() else {
        "training_id": training_id,
        "option": option,
        "model": profile.name,
        "provider": profile.provider,
        "base_model": profile.base_model,
        "profile": asdict(profile),
        "hyperparameters": hp,
        "dataset": str(file.relative_to(ROOT)),
        "dataset_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "created_at": datetime.now(UTC).isoformat(),
        "external": {},
    }
    if (record.get("option"), record["model"]) != (option, profile.name):
        raise SystemExit(
            f"training id {training_id} was prepared for {record.get('option')} on {record['model']!r}, "
            f"not {option} on {profile.name!r}"
        )
    record["external"].update(external)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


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
