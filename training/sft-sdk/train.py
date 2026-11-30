"""LoRA SFT through introspection-transform's trainer: one loop for every provider.

Rows are rendered with the base model's Hugging Face chat template, each trained reply ending at
the model's generation stop token, and trained through the SDK's Fireworks or Tinker adapter,
picked by the profile's provider. A Fireworks run is promoted to
`accounts/<account>/models/<model_prefix>-<training id>`; a Tinker run ends at a `tinker://` path.
Run from training/:

  uv run --extra sdk python sft-sdk/train.py prepare --model glm-5p3-flash             # free: renders and checks the rows
  uv run --extra sdk python sft-sdk/train.py launch <training-id> --model glm-5p3-flash
  uv run --extra sdk python sft-sdk/train.py launch --model inkling-2-mini
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from lib.config import ROOT, load_config
from lib.models import ModelProfile, hyperparameters, load_profile, provider_settings
from lib.runs import files, length_report, new_training_id, read_rows, write_record
from lib.sdk import adapter, tokenizer_and_stops, tokenizer_model

OPTION = "sft-sdk"


def prepare(profile: ModelProfile, hp: dict, rows: list[dict]) -> dict:
    from introspection_transform.trainer import render_example

    tokenizer, stops = tokenizer_and_stops(profile)
    rendered = [render_example(row, tokenizer, stops) for row in rows]
    first = rendered[0]
    return {
        "tokenizer": tokenizer_model(profile),
        "stop_tokens": stops,
        **length_report(
            [len(example.tokens) for example in rendered],
            [int(sum(example.weights)) for example in rendered],
            hp.get("max_seq_len"),
            hp["epochs"],
        ),
        "example_trained_text": tokenizer.decode([t for t, w in zip(first.tokens, first.weights) if w]),
    }


def launch(profile: ModelProfile, hp: dict, rows: list[dict], training_id: str) -> dict:
    from introspection_transform.trainer import train

    tokenizer, stops = tokenizer_and_stops(profile)
    run = train(
        rows,
        adapter(profile, training_id),
        tokenizer,
        base_model=profile.base_model,
        training_id=training_id,
        stop_tokens=stops,
        lora_rank=hp["lora_rank"],
        epochs=hp["epochs"],
        batch_size=hp["batch_size"],
        learning_rate=hp["learning_rate"],
        seed=hp.get("seed", 0),
    )
    for step, metrics in enumerate(run.metrics, 1):
        print(json.dumps({"step": step, **metrics}), flush=True)
    return {"model": run.path, "steps": run.steps}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "launch"])
    parser.add_argument("training_id", nargs="?")
    parser.add_argument("--model", help="A key of train.models; defaults to train.model")
    parser.add_argument("--config", type=Path, default=ROOT / "training/prompt-router.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    profile = load_profile(config, args.model)
    hp = hyperparameters(config, profile)
    settings = provider_settings(config, profile)
    data = files(config)
    rows = read_rows(data.train)
    args.training_id = args.training_id or new_training_id()

    if args.command == "prepare":
        report = prepare(profile, hp, rows)
        record = write_record(args.training_id, OPTION, profile, hp, data.train)
        print(json.dumps({"training_id": args.training_id, "model": profile.name, **report}, indent=2, ensure_ascii=False))
        print(f"recorded in {record.relative_to(ROOT)}", file=sys.stderr)
        sys.exit(0 if report["fits"] else 1)
    if not os.environ.get(settings["key_env"]):
        parser.error(f"{profile.provider} needs {settings['key_env']} set")
    record = write_record(args.training_id, OPTION, profile, hp, data.train)
    print(f"training id {args.training_id}: {record.relative_to(ROOT)}", file=sys.stderr)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = launch(profile, hp, rows, args.training_id)
    write_record(args.training_id, OPTION, profile, hp, data.train, **result)
    print(json.dumps({"training_id": args.training_id, **result}, indent=2))


if __name__ == "__main__":
    main()
