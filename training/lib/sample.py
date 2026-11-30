"""Score a base or trained model on chat JSONL, field by field, with no deployment.

Works for a model from any training option: it samples through introspection-transform's
sampler (Tinker samples a `tinker://` path; Fireworks loads a promoted adapter into a LoRA
session), at temperature 0, on prompts rendered with the base model's chat template, and
scores each reply against the row's reference reply. Sampling is billed per token. Run from
training/:

  uv run --extra sdk python -m lib.sample --model glm-5p3-flash                                  # the base model
  uv run --extra sdk python -m lib.sample --model glm-5p3-flash --trained accounts/<a>/models/<m>
  uv run --extra sdk python -m lib.sample --model inkling-2-mini --trained tinker://<run>/sampler_weights/final
"""

import argparse
import json
import os
from pathlib import Path

from .config import ROOT, load_config, parse_reply
from .models import hyperparameters, load_profile, provider_settings
from .runs import METADATA_KEY, read_rows
from .sdk import adapter, tokenizer_and_stops


def score(text: str, gold: str, config: dict) -> dict:
    reply, expected = parse_reply(text, config), parse_reply(gold, config)
    if expected is None:
        raise ValueError(f"reference is not a valid routing object: {gold[:80]}")
    fields = {key: reply is not None and reply[key] == expected[key] for key in config["schema"]}
    return {"valid": reply is not None, "exact": all(fields.values()), "fields": fields}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="A key of train.models; defaults to train.model")
    parser.add_argument("--trained", help="The trained model (a Fireworks model or a tinker:// path); omitted samples the base model")
    parser.add_argument("--file", type=Path, default=ROOT / "training/out/holdout.jsonl")
    parser.add_argument("--out", type=Path, help="One prediction per line; defaults beside --file")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--training-id", help="Tags the sampling session, so its usage is attributed to the run")
    parser.add_argument("--config", type=Path, default=ROOT / "training/prompt-router.yaml")
    args = parser.parse_args()

    from introspection_transform.trainer import sample

    config = load_config(args.config)
    profile = load_profile(config, args.model)
    hp = hyperparameters(config, profile)
    settings = provider_settings(config, profile)
    if not os.environ.get(settings["key_env"]):
        parser.error(f"{profile.provider} needs {settings['key_env']} set")
    rows = read_rows(args.file)
    rows = rows[: args.limit] if args.limit else rows
    out = args.out or args.file.with_name(f"predictions-{profile.name}-{'tuned' if args.trained else 'base'}.jsonl")

    tokenizer, stops = tokenizer_and_stops(profile)
    predictions = sample(
        rows,
        adapter(profile),
        tokenizer,
        base_model=profile.base_model,
        model=args.trained,
        training_id=args.training_id or "",
        lora_rank=hp["lora_rank"],
        max_tokens=args.max_tokens,
        stop_tokens=stops,
    )
    totals = {"rows": len(rows), "scored": 0, "exact": 0, "valid": 0, "truncated": 0}
    field_hits = {key: 0 for key in config["schema"]}
    with out.open("w") as sink:
        for prediction in predictions:
            record = {"index": prediction.index, "answer_text": prediction.text, "truncated": not prediction.clean}
            totals["truncated"] += record["truncated"]
            if prediction.reference is not None:
                record.update(gold=prediction.reference, **score(prediction.text, prediction.reference, config))
                totals["scored"] += 1
                totals["exact"] += record["exact"]
                totals["valid"] += record["valid"]
                for key, hit in record["fields"].items():
                    field_hits[key] += hit
            sink.write(json.dumps(record) + "\n")
    scored = totals["scored"] or 1
    print(json.dumps({
        "model": profile.name,
        "provider": profile.provider,
        "sampled": args.trained or profile.base_model,
        METADATA_KEY: args.training_id,
        "exact_match": totals["exact"] / scored,
        "valid_object": totals["valid"] / scored,
        "fields": {key: hits / scored for key, hits in field_hits.items()},
        **totals,
        "out": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
