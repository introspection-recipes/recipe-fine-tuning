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

## Recipes

The same prompt-router agent and training package, with a different default model profile:

- **TML**: [recipe-tml-classification](https://github.com/introspection-org/recipe-tml-classification), Inkling 2 Mini on Tinker (Thinking Machines)
- **Fireworks** (this one): [recipe-fireworks-classification](https://github.com/introspection-org/recipe-fireworks-classification), Muse Glimmer 30B on Fireworks

## 1. Run the agent

```bash
introspection check
introspection local -p "Prove that sqrt(2) is irrational"
introspection runtimes create                  # reads .introspection/prompt-router.yaml
introspection tasks create -r prompt-router -e staging --prompt "Write a haiku about autumn"
```

### Chat with it

These prompts check the agent itself: chat with `prompt-router` in the console, or send each with
`introspection tasks create -r prompt-router -e staging --prompt "..."`. Each should come back as
exactly one JSON object, with no prose and no code fence.

```
Prove that the square root of 2 is irrational.
```

`{"complexity": 4, "math": true, "code": false, "reasoning": true, "route": "big model"}`

```
Write a haiku about autumn leaves.
```

`{"complexity": 1, "math": false, "code": false, "reasoning": false, "route": "small model"}`

```
Fix this Python: def add(a, b) return a + b
```

`{"complexity": 2, "math": false, "code": true, "reasoning": false, "route": "big model"}`

The objects above are examples, and the exact field values can differ. What must hold is the
route: big for the proof (it needs math), small for the haiku, big for the fix (it needs code).
The route follows the reply's own fields, which is also what `judges/routing-answer.yaml` checks:
`"small model"` only when `complexity` is 1 or 2 and both `math` and `code` are false, otherwise
`"big model"`. On the last prompt, check the route. A base model has answered it with
`"code": true` and `"route": "small model"`, which breaks that rule; the route should be big.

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
uv run python -m lib.send --data ../train.jsonl -r prompt-router -e staging --limit 50
uv run python -m lib.label --create-tags        # once per project
uv run python -m lib.label out/batches/<batch>.jsonl
uv run python -m lib.build_dataset out/batches/*.jsonl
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
  - `holdout.jsonl`, the eval suite's prompts with their labels, scored by `train.py`;
  - `stats.json`.

`uv run python -m lib.selftest --data ../train.jsonl` runs label and build offline on
a faked export and checks that every example comes back with its original answer.

## 4. Train

`training/prompt-router.yaml` is the Recipe's training spec, in the platform's format
([docs/TRAINING.md](docs/TRAINING.md) §2): the datasets to train on, the holdout, the base model
and provider, and the hyperparameters. The router's own logic, the label-to-field mapping and the
derived `route`, is Recipe code: `training/router_target.py`, which the spec names as its
`target.script`. Those two files are all the training the Recipe ships.

Train it on the platform, which builds the examples from the spec's labels, trains on the
project's `training` endpoint and scores base against tuned on the holdout:

```bash
introspection tasks create --kind training -r prompt-router
```

Or locally, with `training/train.py`, on the files `lib.build_dataset` wrote. It runs the same
introspection-transform trainer and sampler the platform does:

```bash
cd training
export FIREWORKS_API_KEY=...
uv run --extra sdk python train.py                     # free: renders and checks every row
uv run --extra sdk python train.py --launch            # trains, then scores base vs tuned on the holdout
uv run --extra sdk python train.py --launch --base-model accounts/fireworks/models/glm-5p3-flash
```

`--base-model` (a Fireworks base model `train.py` knows the tokenizer of) and `--tokenizer` (its
Hugging Face repo, for any other) override the spec, as a training task's `metadata.training`
does. The run is promoted to `accounts/<account>/models/prompt-router-<training id>`.
`training/out/runs/<training id>.json`
records the run and its scores.

## 5. Prompt the trained model

Every model, base or trained, is prompted the way it was trained: the agent's system prompt from
`agents/agent.yaml`, then the prompt to classify, at temperature 0. The reply is the routing
object. Run these from `training/`:

```bash
SYSTEM=$(uv run python -c "from lib.config import ROOT, load_config, system_prompt; print(system_prompt(load_config(ROOT / 'training/prompt-router.yaml')))")
PROMPT="Write a Java method that checks whether a year is a leap year."
```

### A trained adapter serves once it is loaded

A trained Fireworks adapter answers through the same OpenAI-compatible API, with its model name,
`accounts/<account>/models/prompt-router-<training id>`, once something serves it. Until then
the call returns `404 Model not found, inaccessible, and/or not deployed`.

| Base model | How the trained adapter serves |
| --- | --- |
| `glm-5p3-flash` | Serverless, per token, once Fireworks enables serverless LoRA (Specialized Model Inference) for the account: ask your account team or support@fireworks.ai. Then load it, at no charge: `POST /v1/accounts/<account>/deployedModels` with `{"model": "accounts/<account>/models/<adapter>", "serverless": true}` |
| `muse-glimmer-30b` | Only from an on-demand deployment, billed per GPU-second while it runs. Glimmer has no serverless inference, base or LoRA |

```bash
curl https://api.fireworks.ai/inference/v1/chat/completions \
  -H "Authorization: Bearer $FIREWORKS_API_KEY" \
  -H "Content-Type: application/json" \
  -d "$(jq -n --arg model "accounts/<account>/models/prompt-router-<training id>" --arg system "$SYSTEM" --arg prompt "$PROMPT" '{
        model: $model,
        messages: [{role: "system", content: $system}, {role: "user", content: $prompt}],
        temperature: 0, reasoning_effort: "low"}')"
```

- The base GLM model, `accounts/fireworks/models/glm-5p3-flash`, answers this call today with no
  loading. It reasons, so keep `reasoning_effort: "low"`, or replies can come back empty.
- With nothing serving the adapter, introspection-transform's `sample()` still scores it
  in batch: it loads the adapter into a Serverless Training API session, billed per token.
