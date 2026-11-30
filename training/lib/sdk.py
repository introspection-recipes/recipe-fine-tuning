"""introspection-transform's trainer, set up for a model profile: its adapter, tokenizer and stop tokens.

Shared by sft-sdk/train.py and lib/sample.py; needs `--extra sdk`.
"""

from .models import ModelProfile


def tokenizer_model(profile: ModelProfile) -> str:
    """The Hugging Face repo the tokenizer, chat template and stop tokens come from."""
    return profile.tokenizer_model or profile.base_model.split(":", 1)[0]


def model_id(profile: ModelProfile, training_id: str) -> str:
    return f"{profile.model_prefix}-{training_id}"[:63].rstrip("-")


def adapter(profile: ModelProfile, training_id: str | None = None):
    """The SDK adapter for the profile's provider; a Fireworks one promotes to the run's model."""
    from introspection_transform.trainer import FireworksAdapter, TinkerAdapter

    if profile.provider == "fireworks":
        return FireworksAdapter(output_model_id=model_id(profile, training_id) if training_id else None)
    if profile.provider == "tinker":
        return TinkerAdapter()
    raise SystemExit(f"introspection-transform has no adapter for {profile.provider!r}")


def tokenizer_and_stops(profile: ModelProfile):
    from introspection_transform.trainer import generation_stop_tokens
    from transformers import AutoTokenizer

    name = tokenizer_model(profile)
    return AutoTokenizer.from_pretrained(name), generation_stop_tokens(name)
