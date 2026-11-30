# recipe-fireworks-classification

A toy prompt-routing classifier, built as an Introspection Recipe, whose conversations become a
fine-tuning dataset. The agent reads one prompt and answers with one JSON object saying whether a
small or a big model should serve it. You chat with it, annotate its replies, build a
`{"messages": [...]}` file in the shape of the cookbook's prompt-router example, and train Muse
Glimmer 30B on Fireworks.

```
agents/agent.yaml            the classifier: no tools, its system prompt is the dataset's
judges/routing-answer.yaml   online judge: one valid object whose route follows its own fields
prompts/route-a-prompt.md    a starter prompt for chat
evals/                       30 held-out prompts, one case each, scored field by field
training/                    a Python project: send, label, build the dataset, train
docs/TRAINING.md             the proposal for Training as a platform capability
docs/TRAINING_FORMAT.md      the one dataset format the export produces and both providers read
```

`evals/` and `training/` are left out of the deployed Recipe by `.recipeignore`.

## 1. Run the agent

```bash
introspection check
introspection local -p "Prove that sqrt(2) is irrational"
introspection runtimes create                  # reads .introspection/prompt-router.yaml
introspection tasks create -r prompt-router -e staging --prompt "Write a haiku about autumn"
```

## 2. Evaluate it

```bash
introspection eval approve route-small-01      # each case needs the owner's approval once
introspection eval run -p evals/vitest
```

Each held-out prompt scores six dimensions: a valid object, then each of the five fields. A case
passes only when all six score 1. The build never trains on these prompts.

## 3. Collect, annotate, build

```bash
cd training
uv run python -m router_training.send --data ../train.jsonl -r prompt-router -e staging --limit 50
uv run python -m router_training.label --create-tags        # once per project
uv run python -m router_training.label out/batches/<batch>.jsonl
uv run python -m router_training.build_dataset out/batches/*.jsonl
```

- **send** creates one task per prompt, tagged `batch:<id>`. The expected answer stays in the
  local manifest, because a task's metadata is readable inside the sandbox.
- **label** annotates each reply's chat span through `introspection annotations create`. It adds
  a verdict (`router-correct`, `router-wrong` or `router-needs-review`) and the field labels of
  the right answer (`complexity-1`…`5`, `needs-math`, `needs-code`, `needs-reasoning`,
  `route-small`, `route-big`). Every label is a dataset on the console's Datasets page. A person
  corrects a reply by changing its field labels and adding `router-corrected`.
- **build** exports the conversations with their annotations and writes the files below.
  `training/prompt-router.yaml` maps the labels to targets, and `training/out/` receives:
  - `examples.jsonl`, every example in the [Introspection training format](docs/TRAINING_FORMAT.md)
    with its lineage and labels;
  - `train.jsonl` and `validation.jsonl`, its SFT view, which both providers read;
  - `preference.jsonl`, its chosen/rejected view for preference training;
  - `holdout.jsonl`, the eval suite's prompts with their labels, for `router_training.sample`;
  - `stats.json`.

`uv run python -m router_training.selftest --data ../train.jsonl` runs label and build offline on
a faked export and checks that every example comes back with its original answer.

## 4. Train

A run trains one **model profile** from `train.models` in `training/prompt-router.yaml`. The
profile names the base model, the provider that trains it, and the extra that installs that
provider's dependencies, so choosing a model chooses the provider:

| Profile (`--model`) | Provider | Extra | Base model |
| --- | --- | --- | --- |
| `muse-glimmer-30b` (default) | Fireworks | `muse` | `accounts/fireworks/models/muse-glimmer-30b` |
| `glm-5p3-flash` | Fireworks | `glm53` | `accounts/fireworks/models/glm-5p3-flash` |
| `inkling-2-mini` | Tinker | `tinker` | `thinkingmachines/Inkling-2-Mini:peft:65536:free` |
| `qwen3-8b` | Tinker | `tinker` | `Qwen/Qwen3-8B` |

```bash
export FIREWORKS_API_KEY=...        # or TINKER_API_KEY for a Tinker profile
uv run --extra glm53 python -m router_training.train prepare --model glm-5p3-flash          # free: renders the rows, prints a training id
uv run --extra glm53 python -m router_training.train launch <id> --model glm-5p3-flash      # billable
uv run --extra glm53 python -m router_training.train cleanup <id> --model glm-5p3-flash     # deletes the trained model
```

`prepare` renders every row the way training will, with the profile's tokenizer and renderer, and
reports token counts, what each row trains on, and any row longer than `max_seq_len`. It mints the
run's training id (a UUIDv7) and records it in `training/out/runs/<id>.json`. The same id names the
run on the provider's side: the Fireworks model `<model_prefix>-<id>`, and `introspection_training_id`
in Tinker's `user_metadata`. Pass `--training-id <id>` to `sample` to tag its sampling session too.

- **Fireworks** trains through the cookbook's `sft_loop` recipe on the Serverless Training API, with
  the profile's base model, tokenizer and renderer, and promotes the adapter to
  `accounts/<account>/models/<model_prefix>-<id>`.
- **Tinker** ([SDK](https://github.com/thinking-machines-lab/tinker),
  [cookbook](https://github.com/thinking-machines-lab/tinker-cookbook)) runs a LoRA SFT loop with the
  cookbook's renderer for the base model, and saves sampler weights to a `tinker://` path.

Rows in the [Introspection training format](docs/TRAINING_FORMAT.md) train only their `trainable`
messages; rows without the flags train the last assistant turn. Hyperparameters shared by every
profile are under `train.hyperparameters`; a profile's own `hyperparameters` override them. Adding
a model is a new entry under `train.models`; adding a provider is a module in
`router_training/providers/` that implements `providers/base.py`.

Then score base against tuned on the held-out prompts (`training/out/holdout.jsonl`), with no
deployment. Each run writes one prediction per line and prints exact-match and per-field accuracy:

```bash
uv run --extra glm53 python -m router_training.sample --model glm-5p3-flash                                           # base
uv run --extra glm53 python -m router_training.sample --model glm-5p3-flash --trained accounts/<a>/models/<adapter>   # tuned
uv run --extra tinker python -m router_training.sample --model inkling-2-mini --trained tinker://<run>/sampler_weights/final
```

Base models that reason before answering need room: pass `--max-tokens 2048` when sampling one.
Glimmer LoRA SFT on Fireworks is free only for jobs started before 2026-12-01 00:00 Pacific time;
the Inkling 2 Mini free variant is rate limited and capped at 64K context.

## 5. Prompt the trained model

Every model, base or trained, is prompted the way it was trained: the agent's system prompt from
`agents/agent.yaml`, then the prompt to classify, at temperature 0. The reply is the routing
object. Run these from `training/`:

```bash
SYSTEM=$(uv run python -c "from router_training.config import ROOT, load_config, system_prompt; print(system_prompt(load_config(ROOT / 'training/prompt-router.yaml')))")
PROMPT="Write a Java method that checks whether a year is a leap year."
```

### Tinker: serverless, no deployment

Tinker serves a trained checkpoint through its OpenAI-compatible API: the `tinker://` path that
`train launch` printed is the model name.

```bash
curl https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions \
  -H "Authorization: Bearer $TINKER_API_KEY" \
  -H "Content-Type: application/json" \
  -d "$(jq -n --arg model "tinker://<run>/sampler_weights/final" --arg system "$SYSTEM" --arg prompt "$PROMPT" '{
        model: $model,
        messages: [{role: "system", content: $system}, {role: "user", content: $prompt}],
        temperature: 0, max_completion_tokens: 512, reasoning_effort: 0}')"
```

The same from Python, with the OpenAI SDK (`export SYSTEM PROMPT` first):

```python
import os
from openai import OpenAI

system, prompt = os.environ["SYSTEM"], os.environ["PROMPT"]
client = OpenAI(
    base_url="https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1",
    api_key=os.environ["TINKER_API_KEY"],
)
reply = client.chat.completions.create(
    model="tinker://<run>/sampler_weights/final",
    messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
    temperature=0,
    max_completion_tokens=512,
    extra_body={"reasoning_effort": 0},
)
print(reply.choices[0].message.content)   # {"complexity": 2, "math": false, "code": true, ...}
```

- The base model is the profile's `base_model` in place of the `tinker://` path. Base Inkling
  reasons before it answers, so give it more `max_completion_tokens`.
- This is Tinker's testing endpoint. The production endpoint,
  `https://inference.thinkingmachines.dev/prod/oai/api/v1`, needs access from Tinker's waitlist,
  and takes the model as `<inference model id>;<tinker:// path>`.
- Use `max_completion_tokens`, and put `reasoning_effort` at the top level of a raw request
  (`extra_body` is the SDK's way to send it). `response_format` is ignored: the JSON shape comes
  from training.

### Fireworks: a trained adapter serves once it is loaded

A trained Fireworks adapter answers through the same OpenAI-compatible API, with its model name,
`accounts/<account>/models/<model_prefix>-<training id>`, once something serves it. Until then
the call returns `404 Model not found, inaccessible, and/or not deployed`.

| Profile | How the trained adapter serves |
| --- | --- |
| `glm-5p3-flash` | Serverless, per token, once Fireworks enables serverless LoRA (Specialized Model Inference) for the account: ask your account team or support@fireworks.ai. Then load it, at no charge: `POST /v1/accounts/<account>/deployedModels` with `{"model": "accounts/<account>/models/<adapter>", "serverless": true}` |
| `muse-glimmer-30b` | Only from an on-demand deployment, billed per GPU-second while it runs. Glimmer has no serverless inference, base or LoRA |

```bash
curl https://api.fireworks.ai/inference/v1/chat/completions \
  -H "Authorization: Bearer $FIREWORKS_API_KEY" \
  -H "Content-Type: application/json" \
  -d "$(jq -n --arg model "accounts/<account>/models/router-glm53-<training id>" --arg system "$SYSTEM" --arg prompt "$PROMPT" '{
        model: $model,
        messages: [{role: "system", content: $system}, {role: "user", content: $prompt}],
        temperature: 0, reasoning_effort: "low"}')"
```

- The base GLM model, `accounts/fireworks/models/glm-5p3-flash`, answers this call today with no
  loading. It reasons, so keep `reasoning_effort: "low"`, or replies can come back empty.
- With nothing serving the adapter, `router_training.sample --trained <adapter>` still scores it
  in batch: it loads the adapter into a Serverless Training API session, billed per token.
