"""Fine-tune on the built dataset with the provider training/config.yaml names.

  uv run --extra fireworks python -m router_training.train prepare            # local and free
  uv run --extra fireworks python -m router_training.train launch <run-id>    # billable
  uv run --extra fireworks python -m router_training.train cleanup <run-id>
  uv run --extra tinker python -m router_training.train launch <name>          # with train.provider: tinker
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .config import ROOT, load_config


def fireworks(command: str, run_id: str | None, provider: dict, file: str) -> list[str]:
    args = [sys.executable, "-m", provider["starter"], command]
    if command in ("prepare", "launch"):
        args += ["--file", str(ROOT / file)]
    if command == "launch":
        args += ["--surface", provider["surface"]]
    if run_id:
        args += ["--run-id", run_id]
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "launch", "cleanup"])
    parser.add_argument("run_id", nargs="?")
    parser.add_argument("--config", type=Path, default=ROOT / "training/config.yaml")
    args = parser.parse_args()

    train = load_config(args.config)["train"]
    name = train["provider"]
    provider = train["providers"][name]
    if not os.environ.get(provider["key_env"]):
        parser.error(f"{name} needs {provider['key_env']} set")
    if name == "tinker":
        if args.command != "launch":
            parser.error("tinker has only launch: it trains in one session and needs no prepare or cleanup")
        from .tinker_sft import run

        run(ROOT / train["file"], provider, args.run_id or "prompt-router")
        return
    if name != "fireworks":
        parser.error(f"unknown provider {name!r}")
    if args.command != "prepare" and not args.run_id:
        parser.error(f"{args.command} needs the run id prepare printed")
    sys.exit(subprocess.run(fireworks(args.command, args.run_id, provider, train["file"])).returncode)


if __name__ == "__main__":
    main()
