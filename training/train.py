"""Train prompt-router.yaml on Fireworks, as the platform's `training-run` does, with introspection-transform.

The examples come from a conversations export (the spans the spec's `select` labels pick, each
target built by `router_target.target`, through `span_to_example` and `sft_row`) or from a file
of training-format rows. `train.validation_fraction` of them is held out for a test loss scored
during training, and the spec's holdout cases are sampled from base and tuned and scored after.
Without --launch it only renders and checks every row, free. Run from training/:

  curl -sSL -o ../train.jsonl https://storage.googleapis.com/fireworks-onboarding-datasets/v1/prompt-router/train.jsonl   # the prompt-router dataset, once
  introspection conversations export --include annotations > spans.jsonl
  uv run --extra sdk python train.py --spans spans.jsonl
  uv run --extra sdk python train.py --file ../train.jsonl --launch
  uv run --extra sdk python train.py --file ../train.jsonl --launch --base-model accounts/fireworks/models/glm-5p3-flash
"""

import argparse
import json
import os
import random
import uuid
from pathlib import Path

import yaml
from introspection_transform import GenAiSpan, TrainingConversionError, sft_row, span_to_example
from introspection_transform.trainer import FireworksAdapter, generation_stop_tokens, render_example, sample, train
from transformers import AutoTokenizer

import router_target

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Each Fireworks base model and the Hugging Face repo its tokenizer and stop tokens come from.
TOKENIZERS = {
    "accounts/fireworks/models/muse-glimmer-30b": "meta-models/Muse-Glimmer-30B",
    "accounts/fireworks/models/glm-5p3-flash": "zai-org/GLM-5.3-Flash",
}


def rows_from_spans(path: Path, select: dict) -> list[dict]:
    """The selected spans as SFT rows, each with the target router_target builds from its labels."""
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        span = GenAiSpan.model_validate_json(line)
        labels = set(span.annotation.labels) if span.annotation else set()
        if not labels & set(select["include"]) or labels & set(select.get("exclude", [])):
            continue
        reply = "".join(p.content for m in span.output_messages or [] for p in m.parts if p.type == "text") or None
        built = router_target.target(labels, reply)
        if built is None:
            continue
        try:
            example = span_to_example(span, labels=sorted(labels), reply=built["reply"], rejected=built.get("rejected"))
        except TrainingConversionError:
            continue
        rows.append(sft_row(example))
    return rows


def rows_from_file(path: Path) -> list[dict]:
    """Training-format rows; a row with no `trainable` flags at all trains its last assistant reply."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        messages = row["messages"]
        if not any("trainable" in message for message in messages):
            last = max(i for i, message in enumerate(messages) if message["role"] == "assistant")
            for i, message in enumerate(messages):
                message["trainable"] = i == last
    return rows


def holdout_rows(spec: dict) -> list[dict]:
    """The spec's held-out eval cases as rows: the agent's system prompt, the prompt, the expected reply."""
    agent = next(
        a for a in (yaml.safe_load(p.read_text()) for p in sorted((ROOT / "agents").glob("*.yaml")))
        if a.get("name") == spec.get("agent", "agent")
    )
    system = agent["system_instructions"]["content"].rstrip("\n")
    cases = [json.loads(line) for line in (ROOT / spec["select"]["holdout"]).read_text().splitlines() if line.strip()]
    return [
        {"messages": [
            {"role": "system", "content": system, "trainable": False},
            {"role": "user", "content": case["input"]["prompt"], "trainable": False},
            {"role": "assistant", "content": router_target.to_text(case["expected"]), "trainable": True},
        ]}
        for case in cases
    ]


def score(predictions) -> dict:
    """Exact match and per-field accuracy of each JSON reply against its reference."""
    fields: dict[str, int] = {}
    exact = 0
    for prediction in predictions:
        expected, reply = json.loads(prediction.reference), router_target.parse_reply(prediction.text) or {}
        hits = {key: reply.get(key) == value for key, value in expected.items()}
        exact += all(hits.values())
        for key, hit in hits.items():
            fields[key] = fields.get(key, 0) + hit
    n = len(predictions) or 1
    return {"exact": exact / n, "fields": {key: hits / n for key, hits in fields.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--spans", type=Path, help="A conversations export with annotations")
    source.add_argument("--file", type=Path, help="Training-format rows ({'messages': [...]})")
    parser.add_argument("--launch", action="store_true", help="Train and score; billable")
    parser.add_argument("--base-model", help="A Fireworks base model; overrides the spec")
    parser.add_argument("--tokenizer", help="Its Hugging Face repo, for a base model not in TOKENIZERS")
    args = parser.parse_args()

    spec = yaml.safe_load((HERE / "prompt-router.yaml").read_text())
    hp = spec["train"]
    base = args.base_model or hp["base_model"]
    if not base.startswith("accounts/"):
        raise SystemExit(f"this Recipe trains on Fireworks; {base!r} is not a Fireworks base model")
    tokenizer_name = args.tokenizer or TOKENIZERS.get(base)
    if tokenizer_name is None:
        raise SystemExit(f"no known tokenizer for {base!r}; name its Hugging Face repo with --tokenizer")
    tokenizer, stops = AutoTokenizer.from_pretrained(tokenizer_name), generation_stop_tokens(tokenizer_name)

    rows = rows_from_spans(args.spans, spec["select"]) if args.spans else rows_from_file(args.file)
    order = random.Random(hp["seed"]).sample(range(len(rows)), len(rows))
    held = set(order[: max(1, round(len(rows) * hp["validation_fraction"]))]) if len(rows) > 1 else set()
    train_rows = [row for i, row in enumerate(rows) if i not in held]
    eval_rows = [rows[i] for i in sorted(held)]
    holdout = holdout_rows(spec)
    lengths = [len(render_example(row, tokenizer, stops, hp["max_seq_len"]).tokens) for row in rows]
    report = {"base_model": base, "tokenizer": tokenizer_name, "train_examples": len(train_rows),
              "eval_examples": len(eval_rows), "holdout": len(holdout), "tokens": sum(lengths)}
    if not args.launch:
        print(json.dumps(report, indent=2))
        return
    if not os.environ.get("FIREWORKS_API_KEY"):
        raise SystemExit("Fireworks needs FIREWORKS_API_KEY set")

    training_id = str(uuid.uuid4())
    run = train(train_rows, FireworksAdapter(output_model_id=f"prompt-router-{training_id}"), tokenizer, base_model=base, training_id=training_id,
                lora_rank=hp["lora_rank"], epochs=hp["epochs"], batch_size=hp["batch_size"],
                learning_rate=hp["learning_rate"], seed=hp["seed"], stop_tokens=stops,
                max_seq_len=hp["max_seq_len"], eval_rows=eval_rows, eval_every=hp.get("eval_every", 5),
                on_step=lambda step: print(json.dumps({"step": step.step, "eval_loss": step.eval_loss}), flush=True))
    scores = {
        label: score(sample(holdout, FireworksAdapter(), tokenizer, base_model=base, model=model, training_id=training_id,
                            max_tokens=spec["evaluate"]["max_tokens"], stop_tokens=stops))
        for label, model in (("base", None), ("tuned", run.path))
    }
    result = {**report, "training_id": training_id, "model": run.path, "steps": run.steps,
              "eval_losses": [point.model_dump() for point in run.eval_losses], "refs": run.refs.model_dump(),
              "scores": scores}
    (HERE / "out" / "runs").mkdir(parents=True, exist_ok=True)
    (HERE / "out" / "runs" / f"{training_id}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
