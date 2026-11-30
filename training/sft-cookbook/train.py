"""LoRA SFT through each provider's own cookbook: Fireworks' `sft_loop` recipe, or tinker_cookbook.

The profile (`train.model`, or `--model`) names the base model and its provider; the
provider's module in providers/ trains it with that provider's renderer. Run from training/:

  uv run --extra glm53 python sft-cookbook/train.py prepare --model glm-5p3-flash          # free: renders and checks the rows
  uv run --extra glm53 python sft-cookbook/train.py launch <training-id> --model glm-5p3-flash
  uv run --extra glm53 python sft-cookbook/train.py cleanup <training-id> --model glm-5p3-flash
  uv run --extra tinker python sft-cookbook/train.py launch --model inkling-2-mini
"""

import argparse
import json
import os
import sys
from pathlib import Path

import providers
from lib.config import ROOT, load_config
from lib.models import hyperparameters, load_profile, provider_settings
from lib.runs import files, new_training_id, write_record

OPTION = "sft-cookbook"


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
    data = files(config)
    provider = providers.get(profile)

    if args.training_id is None:
        if args.command == "cleanup":
            parser.error("cleanup needs the training id prepare printed")
        args.training_id = new_training_id()
    refs = provider.refs(profile, args.training_id)

    if args.command == "prepare":
        report = provider.prepare(profile, hp, data)
        record = write_record(args.training_id, OPTION, profile, hp, data.train, **refs)
        print(json.dumps({"training_id": args.training_id, "model": profile.name, **refs, **report}, indent=2, ensure_ascii=False))
        print(f"recorded in {record.relative_to(ROOT)}", file=sys.stderr)
        sys.exit(0 if report["fits"] else 1)
    if args.command == "cleanup":
        provider.cleanup(profile, args.training_id, settings)
        return
    if not os.environ.get(settings["key_env"]):
        parser.error(f"{profile.provider} needs {settings['key_env']} set")
    record = write_record(args.training_id, OPTION, profile, hp, data.train, **refs)
    print(f"training id {args.training_id}: {record.relative_to(ROOT)}", file=sys.stderr)
    result = provider.launch(profile, hp, data, args.training_id, settings)
    write_record(args.training_id, OPTION, profile, hp, data.train, **result)
    print(json.dumps({"training_id": args.training_id, **result}, indent=2))


if __name__ == "__main__":
    main()
