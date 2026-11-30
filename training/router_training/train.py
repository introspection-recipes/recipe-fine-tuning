"""Fine-tune on the built dataset with a model profile from training/prompt-router.yaml.

The profile (`train.model`, or `--model`) names the base model and the provider that trains it,
and the extra that installs that provider's dependencies. Every run has one training id, which
also names the run on the provider's side (docs/TRAINING.md §Correlation); training/out/runs/<id>.json
records the provider's ids against it.

  uv run --extra glm53 python -m router_training.train prepare --model glm-5p3-flash   # free: renders and checks the rows
  uv run --extra glm53 python -m router_training.train launch <training-id> --model glm-5p3-flash   # billable
  uv run --extra glm53 python -m router_training.train cleanup <training-id> --model glm-5p3-flash
  uv run --extra tinker python -m router_training.train launch --model qwen3-8b
"""

import argparse
import hashlib
import json
import os
import secrets
import sys
import time
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from . import providers
from .config import ROOT, load_config
from .models import hyperparameters, load_profile, provider_settings
from .providers.base import METADATA_KEY, Files

__all__ = ["METADATA_KEY", "main"]


def new_training_id() -> str:
    """A UUIDv7 (RFC 9562): 48 bits of Unix milliseconds, then random bits."""
    value = (time.time_ns() // 1_000_000) << 80 | secrets.randbits(80)
    value = (value & ~(0xF << 76)) | (0x7 << 76)
    value = (value & ~(0x3 << 62)) | (0x2 << 62)
    return str(uuid.UUID(int=value))


def write_record(training_id: str, profile, hp: dict, refs: dict, file: Path, **extra) -> Path:
    path = ROOT / "training/out/runs" / f"{training_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(path.read_text()) if path.exists() else {
        "training_id": training_id,
        "model": profile.name,
        "provider": profile.provider,
        "base_model": profile.base_model,
        "profile": asdict(profile),
        "hyperparameters": hp,
        "dataset": str(file.relative_to(ROOT)),
        "dataset_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "created_at": datetime.now(UTC).isoformat(),
        "external": refs,
    }
    if record["model"] != profile.name:
        raise SystemExit(f"training id {training_id} was prepared for model {record['model']!r}, not {profile.name!r}")
    record["external"].update(extra)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "launch", "cleanup"])
    parser.add_argument("training_id", nargs="?")
    parser.add_argument("--model", help="A key of train.models; defaults to train.model")
    parser.add_argument("--config", type=Path, default=ROOT / "training/prompt-router.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    profile = load_profile(config, args.model)
    hp = hyperparameters(config, profile)
    settings = provider_settings(config, profile)
    train = config["train"]
    validation = ROOT / train["validation_file"] if train.get("validation_file") else None
    files = Files(train=ROOT / train["file"], validation=validation if validation and validation.exists() else None)
    provider = providers.get(profile)

    if args.training_id is None:
        if args.command == "cleanup":
            parser.error("cleanup needs the training id prepare printed")
        args.training_id = new_training_id()
    refs = provider.refs(profile, args.training_id)

    if args.command == "prepare":
        report = provider.prepare(profile, hp, files)
        record = write_record(args.training_id, profile, hp, refs, files.train)
        print(json.dumps({"training_id": args.training_id, "model": profile.name, **refs, **report}, indent=2, ensure_ascii=False))
        print(f"recorded in {record.relative_to(ROOT)}", file=sys.stderr)
        sys.exit(0 if report["fits"] else 1)
    if args.command == "cleanup":
        provider.cleanup(profile, args.training_id, settings)
        return
    if not os.environ.get(settings["key_env"]):
        parser.error(f"{profile.provider} needs {settings['key_env']} set")
    record = write_record(args.training_id, profile, hp, refs, files.train)
    print(f"training id {args.training_id}: {record.relative_to(ROOT)}", file=sys.stderr)
    result = provider.launch(profile, hp, files, args.training_id, settings)
    write_record(args.training_id, profile, hp, refs, files.train, **result)
    print(json.dumps({"training_id": args.training_id, **result}, indent=2))


if __name__ == "__main__":
    main()
