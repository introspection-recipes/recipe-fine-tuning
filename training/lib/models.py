"""Model profiles: which base model a run trains, and which provider trains it.

A profile is one entry under `train.models` in the training spec. It names its provider, so
choosing a model chooses the provider, and the provider code never names a model. Everything
model-specific (base model, tokenizer, renderer, the trained model's name prefix, the extra
that installs its dependencies) lives in the profile.
"""

from dataclasses import dataclass, field

HYPERPARAMETERS = ("lora_rank", "lora_alpha", "epochs", "batch_size", "learning_rate", "max_seq_len", "seed")


@dataclass(frozen=True)
class ModelProfile:
    name: str
    provider: str
    extra: str
    base_model: str
    tokenizer_model: str | None = None
    renderer: str | None = None
    model_prefix: str = "router"
    hyperparameters: dict = field(default_factory=dict)


def load_profile(config: dict, name: str | None = None) -> ModelProfile:
    """The profile `name` names, or the spec's default `train.model`."""
    train = config["train"]
    name = name or train["model"]
    models = train["models"]
    if name not in models:
        raise SystemExit(f"unknown model {name!r}; training/prompt-router.yaml defines {', '.join(models)}")
    entry = dict(models[name])
    if entry["provider"] not in train["providers"]:
        raise SystemExit(f"model {name!r} names provider {entry['provider']!r}, which train.providers does not define")
    return ModelProfile(name=name, **entry)


def hyperparameters(config: dict, profile: ModelProfile) -> dict:
    """The spec's shared hyperparameters, with the profile's own overrides on top."""
    merged = {**config["train"]["hyperparameters"], **profile.hyperparameters}
    unknown = set(merged) - set(HYPERPARAMETERS)
    if unknown:
        raise SystemExit(f"unknown hyperparameters: {', '.join(sorted(unknown))}")
    return merged


def provider_settings(config: dict, profile: ModelProfile) -> dict:
    return config["train"]["providers"][profile.provider]
