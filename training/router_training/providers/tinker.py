"""Tinker: LoRA SFT through Tinker's training client, sampled through its sampling client.

Training and sampling render rows with the same tinker_cookbook renderer (the profile's, or the
cookbook's recommendation for the base model), so a trained model sees prompts exactly as it
was trained on them. Rows in the Introspection format train only their `trainable` messages
(the cookbook's `customized` mode). The run ends by saving sampler
weights; their `tinker://` path is the trained model. Tinker's session, run and checkpoints carry
the training id in `user_metadata`.

`base_model` is the Tinker id, suffix included (`...:peft:65536:free` picks the free variant);
`tokenizer_model` names the model the tokenizer and renderer come from when it differs.
"""

import json
import random

from ..models import ModelProfile
from .base import METADATA_KEY, Files, Sampler, length_report, read_rows, train_on_what


def check_dependencies() -> None:
    import tinker  # noqa: F401
    import tinker_cookbook  # noqa: F401


def refs(profile: ModelProfile, training_id: str) -> dict:
    return {"display_name": f"introspection {training_id}", "user_metadata": {METADATA_KEY: training_id}}


def _source_model(profile: ModelProfile) -> str:
    return profile.tokenizer_model or profile.base_model.split(":", 1)[0]


def _renderer(profile: ModelProfile):
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    source = _source_model(profile)
    tokenizer = tokenizer_utils.get_tokenizer(source)
    name = profile.renderer or model_info.get_recommended_renderer_name(source)
    return tokenizer, renderers.get_renderer(name, tokenizer)


def _conversation(row: dict, mode: str) -> list[dict]:
    """The row's messages for `customized` mode. tinker_cookbook's own renderers read `trainable`;
    the tml-renderers ones (Inkling) read `train`. Each message carries both."""
    if mode != "customized":
        return row["messages"]
    return [{**m, "train": bool(m["trainable"])} for m in row["messages"]]


def _datums(renderer, rows: list[dict], max_seq_len: int | None):
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.data import conversation_to_datum

    mode = train_on_what(rows)
    return mode, [
        conversation_to_datum(_conversation(row, mode), renderer, max_seq_len, train_on_what=TrainOnWhat(mode), reduction="mean")
        for row in rows
    ]


def prepare(profile: ModelProfile, hp: dict, files: Files) -> dict:
    tokenizer, renderer = _renderer(profile)
    rows = read_rows(files.train)
    mode, datums = _datums(renderer, rows, None)
    lengths = [datum.model_input.length + 1 for datum in datums]
    trained = [sum(1 for weight in datum.loss_fn_inputs["weights"].tolist() if weight > 0) for datum in datums]
    first = datums[0]
    targets, weights = first.loss_fn_inputs["target_tokens"].tolist(), first.loss_fn_inputs["weights"].tolist()
    return {
        "train_on_what": mode,
        "renderer": type(renderer).__name__,
        **length_report(lengths, trained, hp.get("max_seq_len"), hp["epochs"]),
        "example_trained_text": tokenizer.decode([token for token, weight in zip(targets, weights) if weight > 0]),
    }


def launch(profile: ModelProfile, hp: dict, files: Files, training_id: str, settings: dict) -> dict:
    import tinker
    from tinker import types

    metadata = refs(profile, training_id)["user_metadata"]
    _, renderer = _renderer(profile)
    _, data = _datums(renderer, read_rows(files.train), hp.get("max_seq_len"))
    service = tinker.ServiceClient(display_name=f"introspection {training_id}", user_metadata=metadata)
    training = service.create_lora_training_client(
        base_model=profile.base_model, rank=hp["lora_rank"], user_metadata=metadata
    ).result()
    adam = types.AdamParams(learning_rate=hp["learning_rate"])
    rnd = random.Random(hp.get("seed", 0))
    step = 0
    try:
        for epoch in range(hp["epochs"]):
            rnd.shuffle(data)
            for start in range(0, len(data), hp["batch_size"]):
                result = training.forward_backward(data[start : start + hp["batch_size"]], "cross_entropy")
                training.optim_step(adam).result()
                step += 1
                print(json.dumps({"epoch": epoch, "step": step, "metrics": result.result().metrics}), flush=True)
        path = training.save_weights_for_sampler("final", user_metadata=metadata).result().path
    except BaseException:
        service.close("errored").result()
        raise
    service.close("success", detail=f"{step} steps").result()
    return {"model": path, "steps": step}


def cleanup(profile: ModelProfile, training_id: str, settings: dict) -> None:
    print("tinker: nothing to delete; a run's sampler weights stay under its tinker:// path")


def sampler(profile: ModelProfile, model: str | None, hp: dict, settings: dict, metadata: dict) -> Sampler:
    import tinker
    from tinker import types
    from tinker_cookbook import renderers

    _, renderer = _renderer(profile)
    service = tinker.ServiceClient(display_name="prompt-router-sample", user_metadata=metadata)
    handle = service.create_sampling_client(model_path=model, base_model=None if model else profile.base_model).result()

    def sample(prompt, max_tokens: int):
        params = types.SamplingParams(max_tokens=max_tokens, temperature=0.0, stop=renderer.get_stop_sequences())
        return handle.sample(prompt=prompt, num_samples=1, sampling_params=params)

    def close() -> None:
        service.close("success").result()

    return Sampler(renderer=renderer, sample=sample, close=close, text_of=renderers.get_text_content)
