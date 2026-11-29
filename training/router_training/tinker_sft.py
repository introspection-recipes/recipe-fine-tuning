"""LoRA SFT on Tinker over the built {"messages": [...]} rows.

Reads the SFT view of the Introspection training format (docs/TRAINING_FORMAT.md): each row is
rendered with the base model's chat template, and only the trainable reply's tokens get weight 1. Saves sampler weights at the end and prints their tinker:// path.
"""

import json
import random
from pathlib import Path

import tinker
from tinker import types


def datum(tokenizer, messages: list[dict]) -> types.Datum:
    """One example: everything before the first trainable message is prompt, weight 0."""
    plain = [{key: value for key, value in message.items() if key != "trainable"} for message in messages]
    first = next((index for index, message in enumerate(messages) if message.get("trainable")), len(messages) - 1)
    prompt = tokenizer.apply_chat_template(plain[:first], add_generation_prompt=True, tokenize=True)
    full = tokenizer.apply_chat_template(plain, tokenize=True)
    if full[: len(prompt)] != prompt:
        raise ValueError("the chat template does not extend the prompt with the reply; render this model's rows another way")
    weights = [0.0] * len(prompt) + [1.0] * (len(full) - len(prompt))
    return types.Datum(
        model_input=types.ModelInput.from_ints(full[:-1]),
        loss_fn_inputs={"target_tokens": full[1:], "weights": weights[1:]},
    )


def run(file: Path, provider: dict, training_id: str, metadata: dict[str, str]) -> str:
    """Train, tagging Tinker's session, run and sampler checkpoint with the training id."""
    rows = [json.loads(line)["messages"] for line in file.read_text().splitlines() if line.strip()]
    service = tinker.ServiceClient(display_name=f"introspection {training_id}", user_metadata=metadata)
    training = service.create_lora_training_client(
        base_model=provider["base_model"], rank=provider.get("lora_rank", 8), user_metadata=metadata
    ).result()
    tokenizer = training.get_tokenizer()
    data = [datum(tokenizer, messages) for messages in rows]
    batch = provider.get("batch_size", 16)
    adam = types.AdamParams(learning_rate=provider.get("learning_rate", 1e-4))
    rnd = random.Random(provider.get("seed", 0))
    step = 0
    try:
        for epoch in range(provider.get("epochs", 1)):
            rnd.shuffle(data)
            for start in range(0, len(data), batch):
                result = training.forward_backward(data[start : start + batch], "cross_entropy")
                training.optim_step(adam).result()
                step += 1
                print(json.dumps({"epoch": epoch, "step": step, "metrics": result.result().metrics}))
        path = training.save_weights_for_sampler("final", user_metadata=metadata).result().path
    except BaseException:
        service.close("errored").result()
        raise
    service.close("success", detail=f"{step} steps").result()
    print(json.dumps({"training_id": training_id, "sampler_path": path, "steps": step}))
    return path
