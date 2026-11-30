"""Train prompt-router.yaml locally on Fireworks, as the platform's `training-run` does, with introspection-transform.

Trains on training/out/train.jsonl and scores base vs tuned on training/out/holdout.jsonl (both
from `python -m lib.build_dataset`). Without --launch it only renders and checks every row, free.
--base-model and --tokenizer override the spec, as a training task's metadata.training does.

  uv run --extra sdk python train.py
  uv run --extra sdk python train.py --launch
  uv run --extra sdk python train.py --launch --base-model accounts/fireworks/models/glm-5p3-flash
"""

import argparse
import json
import os
import secrets
import time
import uuid
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
# A Fireworks model id and the Hugging Face repo its tokenizer and stop tokens come from.
TOKENIZERS = {
    "accounts/fireworks/models/muse-glimmer-30b": "meta-models/Muse-Glimmer-30B",
    "accounts/fireworks/models/glm-5p3-flash": "zai-org/GLM-5.3-Flash",
}


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / "out" / name).read_text().splitlines() if line.strip()]


def score(predictions) -> dict:
    """Exact match and per-field accuracy of each JSON reply against its reference."""
    fields: dict[str, int] = {}
    exact = 0
    for prediction in predictions:
        expected = json.loads(prediction.reference)
        try:
            reply = json.loads(prediction.text)
        except json.JSONDecodeError:
            reply = {}
        hits = {key: isinstance(reply, dict) and reply.get(key) == value for key, value in expected.items()}
        exact += all(hits.values())
        for key, hit in hits.items():
            fields[key] = fields.get(key, 0) + hit
    n = len(predictions) or 1
    return {"exact": exact / n, "fields": {key: hits / n for key, hits in fields.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--launch", action="store_true", help="Train and score; billable")
    parser.add_argument("--base-model")
    parser.add_argument("--tokenizer")
    args = parser.parse_args()

    from introspection_transform.trainer import FireworksAdapter, generation_stop_tokens, render_example, sample, train
    from transformers import AutoTokenizer

    spec = yaml.safe_load((HERE / "prompt-router.yaml").read_text())
    hp = spec["train"]
    base = args.base_model or hp["base_model"]
    if hp.get("provider", "fireworks") != "fireworks" or not base.startswith("accounts/"):
        raise SystemExit(f"this Recipe trains on Fireworks; {base!r} is not a Fireworks base model")
    tokenizer_name = args.tokenizer or TOKENIZERS.get(base)
    if tokenizer_name is None:
        raise SystemExit(f"no known tokenizer for {base!r}; name its Hugging Face repo with --tokenizer")
    tokenizer, stops = AutoTokenizer.from_pretrained(tokenizer_name), generation_stop_tokens(tokenizer_name)
    train_rows, holdout = rows("train.jsonl"), rows("holdout.jsonl")

    lengths = [len(render_example(row, tokenizer, stops).tokens) for row in train_rows]
    report = {"base_model": base, "provider": "fireworks", "tokenizer": tokenizer_name, "rows": len(train_rows),
              "holdout": len(holdout), "tokens": sum(lengths), "longest": max(lengths)}
    if max(lengths) > hp["max_seq_len"]:
        raise SystemExit(f"{sum(n > hp['max_seq_len'] for n in lengths)} rows exceed max_seq_len {hp['max_seq_len']}")
    if not args.launch:
        print(json.dumps(report, indent=2))
        return
    if not os.environ.get("FIREWORKS_API_KEY"):
        raise SystemExit("Fireworks needs FIREWORKS_API_KEY set")

    value = (time.time_ns() // 1_000_000) << 80 | secrets.randbits(80)  # a UUIDv7 training id
    training_id = str(uuid.UUID(int=(value & ~(0xF << 76) | 0x7 << 76) & ~(0x3 << 62) | 0x2 << 62))
    adapter = FireworksAdapter(output_model_id=f"prompt-router-{training_id}")
    run = train(train_rows, adapter, tokenizer, base_model=base, training_id=training_id, stop_tokens=stops,
                lora_rank=hp["lora_rank"], epochs=hp["epochs"], batch_size=hp["batch_size"],
                learning_rate=hp["learning_rate"], seed=hp["seed"])
    scores = {
        label: score(sample(holdout, adapter, tokenizer, base_model=base, model=model, training_id=training_id,
                            lora_rank=hp["lora_rank"], max_tokens=spec["evaluate"]["max_tokens"], stop_tokens=stops))
        for label, model in (("base", None), ("tuned", run.path))
    }
    result = {**report, "training_id": training_id, "model": run.path, "steps": run.steps, "scores": scores}
    (HERE / "out" / "runs").mkdir(parents=True, exist_ok=True)
    (HERE / "out" / "runs" / f"{training_id}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
