"""Fine-tune on the built dataset with the provider training/prompt-router.yaml names.

Every run has one training id, which also names the run on the provider's side (docs/TRAINING.md
§Correlation): the Fireworks model is `muse-starter-sl-<training id>`, and Tinker's session, run
and checkpoints carry it in `user_metadata`. training/out/runs/<training id>.json records the
provider's ids against it.

  uv run --extra fireworks python -m router_training.train prepare                 # mints the id; free
  uv run --extra fireworks python -m router_training.train launch <training-id>    # billable
  uv run --extra fireworks python -m router_training.train cleanup <training-id>
  uv run --extra tinker python -m router_training.train launch                     # with train.provider: tinker
"""

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from .config import ROOT, load_config

METADATA_KEY = "introspection_training_id"


def new_training_id() -> str:
    """A UUIDv7 (RFC 9562): 48 bits of Unix milliseconds, then random bits."""
    value = (time.time_ns() // 1_000_000) << 80 | secrets.randbits(80)
    value = (value & ~(0xF << 76)) | (0x7 << 76)
    value = (value & ~(0x3 << 62)) | (0x2 << 62)
    return str(uuid.UUID(int=value))


def provider_refs(name: str, training_id: str) -> dict:
    """Where the training id appears on the provider's side, known before the run starts."""
    if name == "fireworks":
        return {"model_id": f"muse-starter-sl-{training_id}"[:63].rstrip("-"), "starter_run_id": training_id}
    return {"display_name": f"introspection {training_id}", "user_metadata": {METADATA_KEY: training_id}}


def write_record(training_id: str, name: str, provider: dict, file: Path, **extra) -> Path:
    path = ROOT / "training/out/runs" / f"{training_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(path.read_text()) if path.exists() else {
        "training_id": training_id,
        "provider": name,
        "base_model": provider["base_model"],
        "dataset": str(file.relative_to(ROOT)),
        "dataset_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "created_at": datetime.now(UTC).isoformat(),
        "external": provider_refs(name, training_id),
    }
    record["external"].update(extra)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def fireworks(command: str, training_id: str, provider: dict, file: Path) -> list[str]:
    args = [sys.executable, "-m", provider["starter"], command, "--run-id", training_id]
    if command in ("prepare", "launch"):
        args += ["--file", str(file)]
    if command == "launch":
        args += ["--surface", provider["surface"]]
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "launch", "cleanup"])
    parser.add_argument("training_id", nargs="?")
    parser.add_argument("--config", type=Path, default=ROOT / "training/prompt-router.yaml")
    args = parser.parse_args()

    train = load_config(args.config)["train"]
    name = train["provider"]
    provider = train["providers"][name]
    file = ROOT / train["file"]
    if not os.environ.get(provider["key_env"]):
        parser.error(f"{name} needs {provider['key_env']} set")
    if name not in ("fireworks", "tinker"):
        parser.error(f"unknown provider {name!r}")
    if name == "tinker" and args.command != "launch":
        parser.error("tinker has only launch: it trains in one session and needs no prepare or cleanup")
    if args.training_id is None:
        if args.command == "cleanup" or (name == "fireworks" and args.command == "launch"):
            parser.error(f"{args.command} needs the training id prepare printed")
        args.training_id = new_training_id()
    record = write_record(args.training_id, name, provider, file)
    print(f"training id {args.training_id}: {record.relative_to(ROOT)}", file=sys.stderr)

    if name == "tinker":
        from .tinker_sft import run

        sampler_path = run(file, provider, args.training_id, {METADATA_KEY: args.training_id})
        write_record(args.training_id, name, provider, file, sampler_path=sampler_path)
        return
    sys.exit(subprocess.run(fireworks(args.command, args.training_id, provider, file)).returncode)


if __name__ == "__main__":
    main()
