"""Fireworks: LoRA SFT on the Serverless Training API through the cookbook's `sft_loop` recipe.

The recipe takes the base model, tokenizer and renderer as configuration, so one code path
trains every Fireworks model; the profile supplies them. The trained adapter is promoted to
`accounts/<account>/models/<model_prefix>-<training id>`.
"""

import logging
import os

from lib.config import ROOT
from lib.models import ModelProfile
from lib.runs import Files, length_report, read_rows, train_on_what

# Settings the recipe defaults differently from the Muse Glimmer starter this replaces.
OPTIMIZER = {"grad_clip_norm": 1.0, "adam_beta2": 0.999, "weight_decay": 0.0}


def check_dependencies() -> None:
    import fireworks.training.sdk  # noqa: F401
    import training.recipes.sft_loop  # noqa: F401


def model_id(profile: ModelProfile, training_id: str) -> str:
    return f"{profile.model_prefix}-{training_id}"[:63].rstrip("-")


def refs(profile: ModelProfile, training_id: str) -> dict:
    return {"model_id": model_id(profile, training_id)}


def _renderer(profile: ModelProfile):
    from training.model_defaults import resolve_tokenizer_model
    from training.renderer import get_renderer
    from training.renderer.model_selection import resolve_exact_model_renderer
    from training.renderer.tokenizer import get_tokenizer

    tokenizer_model = profile.tokenizer_model or resolve_tokenizer_model(profile.base_model, "")
    tokenizer = get_tokenizer(tokenizer_model)
    name = profile.renderer or resolve_exact_model_renderer(tokenizer_model)
    return tokenizer_model, tokenizer, get_renderer(name, tokenizer)


def prepare(profile: ModelProfile, hp: dict, files: Files) -> dict:
    from training.utils.supervised import render_messages_to_datums

    _, tokenizer, renderer = _renderer(profile)
    rows = read_rows(files.train)
    mode = train_on_what(rows)
    rendered = []
    for row in rows:
        datums = render_messages_to_datums(row["messages"], renderer=renderer, train_on_what=mode, tools=row.get("tools"))
        rendered += datums if isinstance(datums, list) else [datums]
    first = rendered[0]
    return {
        "train_on_what": mode,
        **length_report(
            [len(item.token_ids) for item in rendered],
            [sum(1 for weight in item.token_weights if weight > 0) for item in rendered],
            hp.get("max_seq_len"),
            hp["epochs"],
        ),
        "example_trained_text": tokenizer.decode(
            [token for token, weight in zip(first.token_ids, first.token_weights) if weight > 0]
        ),
    }


def _account() -> str:
    from fireworks import Fireworks

    if os.environ.get("FIREWORKS_ACCOUNT_ID"):
        return os.environ["FIREWORKS_ACCOUNT_ID"]
    first = next(iter(Fireworks().accounts.list(page_size=1)), None)
    if first is None:
        raise SystemExit("could not resolve the Fireworks account for this key; set FIREWORKS_ACCOUNT_ID")
    return first.name.split("/")[-1]


def launch(profile: ModelProfile, hp: dict, files: Files, training_id: str, settings: dict) -> dict:
    import training.recipes.sft_loop as sft_loop

    if not hp.get("max_seq_len"):
        raise SystemExit("serverless training needs max_seq_len: the pool has no training shape to infer it from")
    tokenizer_model, _, _ = _renderer(profile)
    log_path = ROOT / "training/out/runs" / training_id / "log"
    log_path.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = sft_loop.Config(
        serverless=True,
        log_path=str(log_path),
        base_model=profile.base_model,
        tokenizer_model=tokenizer_model,
        renderer_name=profile.renderer or "",
        dataset=str(files.train),
        evaluation_dataset=str(files.validation) if files.validation else "",
        train_on_what=train_on_what(read_rows(files.train)),
        lora_rank=hp["lora_rank"],
        lora_alpha=hp.get("lora_alpha", 32),
        epochs=hp["epochs"],
        batch_size=hp["batch_size"],
        learning_rate=hp["learning_rate"],
        max_seq_len=hp["max_seq_len"],
        seed=hp.get("seed", 0),
        output_model_id=model_id(profile, training_id),
        # Promotion happens before the recipe exits; closing then frees the account's concurrent-run
        # slot for the base model at once, instead of when the session expires (a second run or a
        # sampling session on the same base model gets a 429 until then).
        close_session_on_exit=True,
        **OPTIMIZER,
    )
    sft_loop.main(config)
    return {"model": f"accounts/{_account()}/models/{model_id(profile, training_id)}", "log_path": str(log_path.relative_to(ROOT))}


def cleanup(profile: ModelProfile, training_id: str, settings: dict) -> None:
    from fireworks import Fireworks, NotFoundError

    account = _account()
    try:
        Fireworks(account_id=account).models.delete(model_id(profile, training_id))
        print(f"deleted accounts/{account}/models/{model_id(profile, training_id)}")
    except NotFoundError:
        print(f"accounts/{account}/models/{model_id(profile, training_id)} does not exist")
