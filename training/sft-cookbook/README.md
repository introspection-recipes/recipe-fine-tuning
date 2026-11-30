# sft-cookbook: LoRA SFT through each provider's own cookbook

Each provider trains with its own maintained recipe and renderer:

| Provider | Trains with | Extra |
| --- | --- | --- |
| Fireworks | `training.recipes.sft_loop` from `fireworks-training-cookbook`, on the Serverless Training API | the profile's (`muse`, `glm53`) |
| Tinker | a LoRA loop over `tinker_cookbook`'s renderer and `conversation_to_datum` | `tinker` |

```bash
cd training
uv run --extra glm53 python sft-cookbook/train.py prepare --model glm-5p3-flash          # free: renders and checks the rows
uv run --extra glm53 python sft-cookbook/train.py launch <training-id> --model glm-5p3-flash
uv run --extra glm53 python sft-cookbook/train.py cleanup <training-id> --model glm-5p3-flash   # deletes the trained model
```

- **Fireworks:** `sft_loop` takes the profile's base model, tokenizer and renderer, the shared
  hyperparameters, `max_seq_len`, gradient clipping at 1.0, and the validation file when there
  is one, saves resumable checkpoints and promotes the adapter to
  `accounts/<account>/models/<model_prefix>-<training id>`.
- **Tinker:** the run saves sampler weights to a `tinker://` path.
- Rows in the Introspection training format train only their `trainable` messages (the
  cookbooks' `customized` mode).

Each provider is a module in `providers/` implementing `providers/base.py`. Score the result
with `python -m lib.sample` (see `../../README.md`).
