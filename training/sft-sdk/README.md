# sft-sdk: LoRA SFT through introspection-transform

One training loop for every provider: `introspection_transform.trainer` from
[introspection-python-sdk](https://github.com/introspection-org/introspection-python-sdk/tree/main/packages/introspection-transform).
The profile picks the provider (`--model`, a key of `train.models` in `../prompt-router.yaml`).

```bash
cd training
uv run --extra sdk python sft-sdk/train.py prepare --model inkling-2-mini     # free: renders and checks the rows
uv run --extra sdk python sft-sdk/train.py launch <training-id> --model inkling-2-mini
```

- **Rendering:** each row goes through the base model's Hugging Face chat template; only the
  `trainable` reply is weighted, and it ends at the model's generation stop token. On the four
  profiles this matches the providers' own renderers token for token.
- **Training:** the SDK's Fireworks or Tinker adapter runs `forward_backward` and `optim_step`
  per batch with the shared hyperparameters.
- **Output:** a Fireworks run is promoted to `accounts/<account>/models/<model_prefix>-<training id>`;
  a Tinker run ends at a `tinker://…/sampler_weights/final` path. Both go in
  `out/runs/<training id>.json`.

Compared with `sft-cookbook/`: no provider cookbook is needed and the loop is the same for
both providers, but the SDK takes fewer settings (no `max_seq_len`, gradient clipping or LoRA
alpha; the provider's defaults apply), and has no checkpoint and resume yet.

Score the result with `python -m lib.sample` (see `../../README.md`).
