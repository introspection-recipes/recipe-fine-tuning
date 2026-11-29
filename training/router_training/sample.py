"""Batch-sample a model on chat JSONL and score it field by field, with no deployment.

The same loop for either provider: render each prompt with the base model's renderer, sample at
temperature 0 through the provider's sampler, parse the reply and score it against the last
assistant message (the reference). Built from the Fireworks batch_sample.py recipe; the Tinker
client is the same loop over Tinker's sampling client. Sampling is billed per token.

  uv run --extra fireworks python -m router_training.sample --model accounts/<a>/models/<adapter>
  uv run --extra fireworks python -m router_training.sample                 # the base model
  uv run --extra tinker python -m router_training.sample --model tinker://<run>/sampler_weights/<name>
"""

import argparse
import json
import os
from pathlib import Path

from .config import ROOT, load_config, parse_reply
from .train import METADATA_KEY


def references(rows: list[dict]) -> list[tuple[list[dict], str | None]]:
    """Each row's prompt messages and its reference reply (the last assistant message), trainable flags dropped."""
    out = []
    for row in rows:
        messages = [{key: value for key, value in m.items() if key != "trainable"} for m in row["messages"]]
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


def fireworks_client(provider: dict, model: str | None, rank: int, metadata: dict[str, str]):
    """Fireworks serverless: load the promoted adapter into a LoRA session and sample its snapshot."""
    from fireworks.training import sdk
    from fireworks.training.sdk import FiretitanServiceClient
    from training.renderer import get_renderer, get_text_content
    from training.renderer.tokenizer import get_tokenizer
    from training.utils.serverless import enable_serverless_supervised_409_retry, serverless_base_url

    tokenizer = get_tokenizer(provider["tokenizer_model"])
    renderer = get_renderer(provider["renderer"], tokenizer)
    service = FiretitanServiceClient(
        api_key=os.environ[provider["key_env"]],
        base_url=serverless_base_url(os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai")),
        user_metadata=metadata,
    )
    enable_serverless_supervised_409_retry(service)
    if model:
        client = service.create_lora_training_client(base_model=provider["base_model"], rank=rank, alpha=provider.get("lora_alpha", 32))
        client.load_adapter(model).result()
        path = client.save_weights_for_sampler("batch-sample").result().path
        sampler = service.create_sampling_client(model_path=path, tokenizer=tokenizer)
    else:
        sampler = service.create_sampling_client(base_model=provider["base_model"], tokenizer=tokenizer)

    def sample(prompt, max_tokens: int):
        params = sdk.SamplingParams(max_tokens=max_tokens, temperature=0.0, stop=renderer.get_stop_sequences())
        return sampler.sample(prompt=prompt, num_samples=1, sampling_params=params)

    def close() -> None:
        getattr(sampler, "close", lambda: None)()
        service.close()

    return renderer, get_text_content, sample, close


def tinker_client(provider: dict, model: str | None, rank: int, metadata: dict[str, str]):
    """Tinker: a sampling client over the saved sampler weights, or over the base model."""
    import tinker
    from tinker import types
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    base = provider["base_model"]
    tokenizer = tokenizer_utils.get_tokenizer(base)
    renderer = renderers.get_renderer(provider.get("renderer") or model_info.get_recommended_renderer_name(base), tokenizer)
    service = tinker.ServiceClient(display_name="prompt-router-sample", user_metadata=metadata)
    sampler = service.create_sampling_client(model_path=model, base_model=None if model else base).result()

    def sample(prompt, max_tokens: int):
        params = types.SamplingParams(max_tokens=max_tokens, temperature=0.0, stop=renderer.get_stop_sequences())
        return sampler.sample(prompt=prompt, num_samples=1, sampling_params=params)

    def close() -> None:
        service.close("success").result()

    return renderer, renderers.get_text_content, sample, close


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="The trained model to sample; omitted samples the base model")
    parser.add_argument("--file", type=Path, default=ROOT / "training/out/holdout.jsonl")
    parser.add_argument("--out", type=Path, help="One prediction per line; defaults beside --file")
    parser.add_argument("--lora-rank", type=int, default=8, help="Must match the adapter's training rank")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--training-id", help="Tags the provider's sampling session, so its usage is attributed to the run")
    parser.add_argument("--config", type=Path, default=ROOT / "training/prompt-router.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    train = config["train"]
    name = train["provider"]
    provider = train["providers"][name]
    if not os.environ.get(provider["key_env"]):
        parser.error(f"{name} needs {provider['key_env']} set")
    rows = [json.loads(line) for line in args.file.read_text().splitlines() if line.strip()]
    rows = rows[: args.limit] if args.limit else rows
    out = args.out or args.file.with_name(f"predictions-{name}-{'tuned' if args.model else 'base'}.jsonl")

    clients = {"fireworks": fireworks_client, "tinker": tinker_client}
    metadata = {METADATA_KEY: args.training_id, "purpose": "evaluate"} if args.training_id else {}
    renderer, text_of, sample, close = clients[name](provider, args.model, args.lora_rank, metadata)
    pairs = references(rows)
    totals = {"rows": len(rows), "scored": 0, "exact": 0, "valid": 0, "truncated": 0}
    field_hits = {key: 0 for key in config["schema"]}
    try:
        prompts = [renderer.build_generation_prompt(messages) for messages, _ in pairs]
        futures = [sample(prompt, args.max_tokens) for prompt in prompts]
        with out.open("w") as sink:
            for index, ((_, gold), future) in enumerate(zip(pairs, futures)):
                result = future.result()
                message, termination = renderer.parse_response(list(result.sequences[0].tokens))
                text = text_of(message)
                record = {"index": index, "answer_text": text, "truncated": not termination.is_clean}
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
        close()
    scored = totals["scored"] or 1
    print(json.dumps({
        "provider": name,
        "model": args.model or provider["base_model"],
        "exact_match": totals["exact"] / scored,
        "valid_object": totals["valid"] / scored,
        "fields": {key: hits / scored for key, hits in field_hits.items()},
        **totals,
        "out": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
