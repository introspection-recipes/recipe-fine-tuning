"""Batch-sample a model on chat JSONL and score it field by field, with no deployment.

The same loop for every provider: render each prompt with the profile's renderer, sample at
temperature 0 through the provider's sampler, parse the reply and score it against the last
assistant message (the reference). Sampling is billed per token.

  uv run --extra glm53 python -m router_training.sample --model glm-5p3-flash                            # the base model
  uv run --extra glm53 python -m router_training.sample --model glm-5p3-flash --trained accounts/<a>/models/<adapter>
  uv run --extra tinker python -m router_training.sample --model qwen3-8b --trained tinker://<run>/sampler_weights/<name>
"""

import argparse
import json
import os
from pathlib import Path

from . import providers
from .config import ROOT, load_config, parse_reply
from .models import hyperparameters, load_profile, provider_settings
from .providers.base import METADATA_KEY, read_rows, without_flags


def references(rows: list[dict]) -> list[tuple[list[dict], str | None]]:
    """Each row's prompt messages and its reference reply (the last assistant message), trainable flags dropped."""
    out = []
    for row in rows:
        messages = without_flags(row["messages"])
        if messages and messages[-1]["role"] == "assistant":
            out.append((messages[:-1], str(messages[-1]["content"])))
        else:
            out.append((messages, None))
    return out


def score(text: str, gold: str, config: dict) -> dict:
    reply, expected = parse_reply(text, config), parse_reply(gold, config)
    if expected is None:
        raise ValueError(f"reference is not a valid routing object: {gold[:80]}")
    fields = {key: reply is not None and reply[key] == expected[key] for key in config["schema"]}
    return {"valid": reply is not None, "exact": all(fields.values()), "fields": fields}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="A key of train.models; defaults to train.model")
    parser.add_argument("--trained", help="The trained model to sample (a Fireworks model or a tinker:// path); omitted samples the base model")
    parser.add_argument("--file", type=Path, default=ROOT / "training/out/holdout.jsonl")
    parser.add_argument("--out", type=Path, help="One prediction per line; defaults beside --file")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--training-id", help="Tags the provider's sampling session, so its usage is attributed to the run")
    parser.add_argument("--config", type=Path, default=ROOT / "training/prompt-router.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    profile = load_profile(config, args.model)
    hp = hyperparameters(config, profile)
    settings = provider_settings(config, profile)
    if not os.environ.get(settings["key_env"]):
        parser.error(f"{profile.provider} needs {settings['key_env']} set")
    rows = read_rows(args.file)
    rows = rows[: args.limit] if args.limit else rows
    out = args.out or args.file.with_name(f"predictions-{profile.name}-{'tuned' if args.trained else 'base'}.jsonl")

    metadata = {METADATA_KEY: args.training_id, "purpose": "evaluate"} if args.training_id else {}
    sampler = providers.get(profile).sampler(profile, args.trained, hp, settings, metadata)
    pairs = references(rows)
    totals = {"rows": len(rows), "scored": 0, "exact": 0, "valid": 0, "truncated": 0}
    field_hits = {key: 0 for key in config["schema"]}
    try:
        prompts = [sampler.renderer.build_generation_prompt(messages) for messages, _ in pairs]
        futures = [sampler.sample(prompt, args.max_tokens) for prompt in prompts]
        with out.open("w") as sink:
            for index, ((_, gold), future) in enumerate(zip(pairs, futures)):
                result = future.result()
                text, clean = sampler.parse(list(result.sequences[0].tokens))
                record = {"index": index, "answer_text": text, "truncated": not clean}
                totals["truncated"] += record["truncated"]
                if gold is not None:
                    record.update(gold=gold, **score(text, gold, config))
                    totals["scored"] += 1
                    totals["exact"] += record["exact"]
                    totals["valid"] += record["valid"]
                    for key, hit in record["fields"].items():
                        field_hits[key] += hit
                sink.write(json.dumps(record) + "\n")
    finally:
        sampler.close()
    scored = totals["scored"] or 1
    print(json.dumps({
        "model": profile.name,
        "provider": profile.provider,
        "sampled": args.trained or profile.base_model,
        "exact_match": totals["exact"] / scored,
        "valid_object": totals["valid"] / scored,
        "fields": {key: hits / scored for key, hits in field_hits.items()},
        **totals,
        "out": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
