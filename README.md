# Fine-tune classification with Fireworks

A toy prompt-routing classifier, built as an Introspection Recipe, whose conversations become a
fine-tuning dataset. The agent reads one prompt and answers with one JSON object saying whether a
small or a big model should serve it. You chat with it, annotate its replies, build a
`{"messages": [...]}` file in the shape of the cookbook's prompt-router example, and train GLM 5.3
Flash on Fireworks, the model the agent itself runs.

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
- **Fireworks** (this one): [recipe-fireworks-classification](https://github.com/introspection-org/recipe-fireworks-classification), GLM 5.3 Flash on Fireworks

## Quick start: from a dataset to a trained model

The whole path from the CLI in a new project, then the same from the console. It needs
`introspection` 0.107 or later (`conversations import`, `tasks create --label` and `--training`,
and `endpoints create --provider`), [uv](https://docs.astral.sh/uv/), and a Fireworks key as
`FIREWORKS_API_KEY`.

**Publish the Recipe as a Runtime** in the project you log in to:

```bash
introspection login
introspection runtimes create --yes                   # prompt-router, from this checkout
```

**Give the project the Fireworks key.** It's stored write-only, and one LLM key both trains and
serves: the agent, its training and the trained model all use it.

```bash
introspection bindings credentials create --name FIREWORKS_API_KEY --from-env FIREWORKS_API_KEY
introspection bindings endpoints create --kind llm --name fireworks \
  --provider fireworks --credential FIREWORKS_API_KEY
```

**Import the labelled dataset.** Download Fireworks' 600-row prompt-router dataset, replacing
any earlier copy. `collect.seed` labels each answer as a person checking it would:
`router-correct` and its field labels (`complexity-3`, `needs-math`, `route-big`, ...). The
import loads each row as a conversation on the Runtime with those labels, and
`--label router-seed` marks the whole import. Every step runs from the repository's root.

```bash
curl -sSL -o train.jsonl https://storage.googleapis.com/fireworks-onboarding-datasets/v1/prompt-router/train.jsonl
uv run --directory training python -m collect.seed    # writes train.labelled.jsonl
introspection conversations import train.labelled.jsonl \
  -r prompt-router -e staging --label router-seed --wait
```

The task's result counts the conversations and labels it wrote and names any line it refused.
Each label is now a dataset on the console's Datasets page; `router-seed` holds the 600.

**Train on a label.** A training task given `--label` trains on that label's rows. From this
checkout it takes the base model from the spec (GLM 5.3 Flash) and the project's
one LLM key. Opening the task shows the run's page, where the train and test loss draw
as it goes:

```bash
TRAINING=$(introspection tasks create --kind training -r prompt-router -e staging \
  --label router-seed --max-steps 5 --query task.id -o table)
introspection open --task $TRAINING --wait
```

`--max-steps 5` keeps the first run to a few minutes (Fireworks' trainer takes a minute or so to warm
up); leave it off for the spec's full run. The
run saves the label's rows as its dataset file (Export on its page), holds 10% out for a test
loss every 5 steps and after the last, and trains on Fireworks, billed per token at its rates.
`--wait` returns when the run ends, or when Return to agent is clicked on the page, and prints
the run's result.

**Chat with the trained model.** A task on the Runtime with `--training` runs the trained model
in place of the agent's own; open its live chat and keep talking:

```bash
CHAT=$(introspection tasks create -r prompt-router -e staging --training $TRAINING \
  --prompt "Write a Java method that checks whether a year is a leap year." --query task.id -o table)
introspection open --task $CHAT
```

It answers with the routing object. Fireworks serves a trained GLM adapter only once it enables
serverless LoRA for the account ([Prompt the trained model](#5-prompt-the-trained-model)); until
then the spec's fallback answers, the base GLM 5.3 Flash, so the chat runs either way.

**The same from the console.** Publish the Runtime and add a Fireworks LLM key under the project's
Bindings (New Binding → LLM Key → Fireworks). The import runs from the CLI. Then open the `router-seed` dataset, press
**Train**, and pick the Fireworks key and GLM 5.3 Flash. The training's page follows the loss
and test loss live, links to the run on Fireworks, exports the dataset it trained on, and opens a
chat with the trained model.

The sections below take each part further: the agent itself, its evaluation, labelling its own
replies, and training locally.

## 1. Run the agent

Locally, then on the Runtime the [quick start](#quick-start-from-a-dataset-to-a-trained-model)
published:

```bash
introspection check
introspection local -p "Prove that sqrt(2) is irrational"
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

## 3. Label the agent's own replies

The quick start imports a dataset whose answers are already right. Real traffic is the agent's
own replies, which a person checks. `collect` does that for the same prompts: it sends each to
the agent and labels its reply against the dataset's answer.

```bash
cd training
curl -sSL -o ../train.jsonl https://storage.googleapis.com/fireworks-onboarding-datasets/v1/prompt-router/train.jsonl   # once
uv run python -m collect.send --data ../train.jsonl -r prompt-router -e staging --limit 50
uv run python -m collect.label --create-tags        # once per project
uv run python -m collect.label out/batches/<batch>.jsonl
```

- **send** creates one task per prompt, tagged `batch:<id>`. The expected answer stays in the
  local manifest, because a task's metadata is readable inside the sandbox.
- **label** annotates each reply's chat span through `introspection annotations create`. It adds
  a verdict (`router-correct`, `router-wrong` or `router-needs-review`) and the field labels of
  the right answer (`complexity-1`…`5`, `needs-math`, `needs-code`, `needs-reasoning`,
  `route-small`, `route-big`). A person corrects a reply by changing its field labels and adding
  `router-corrected`.

These labels are the same datasets the import writes, so a training on `--label router-correct`
trains on the imported rows and the checked replies together.

## 4. Train

`training/prompt-router.yaml` is the Recipe's training spec, in the platform's format
([docs/TRAINING.md](docs/TRAINING.md) §2): the datasets to train on, the holdout, the base model
and provider, and the hyperparameters. The router's own logic, the label-to-field mapping and the
derived `route`, is Recipe code: `training/router_target.py`, which the spec names as its
`target.script`. Those two files are all the training the Recipe ships.

On the platform, a training task trains on any label, or several:

```bash
introspection tasks create --kind training -r prompt-router -e staging --label router-correct --label router-corrected
introspection tasks create --kind training -r prompt-router -e staging --label router-seed --max-steps 40
```

The platform doesn't read the spec yet: the CLI takes the base model and step count from it, and the run's other settings are the platform's defaults.

Or locally, with `training/train.py`, which makes the same introspection-transform calls the
platform's `training-run` does. Its examples come from a conversations export with annotations
(the spans `select` picks, each target built by `router_target.py`, through `span_to_example`
and `sft_row`) or from a file of chat rows:

```bash
cd training
export FIREWORKS_API_KEY=...
introspection conversations export --include annotations > spans.jsonl
curl -sSL -o ../train.jsonl https://storage.googleapis.com/fireworks-onboarding-datasets/v1/prompt-router/train.jsonl   # for --file, once
uv run --extra sdk python train.py --spans spans.jsonl            # free: renders and checks every row
uv run --extra sdk python train.py --spans spans.jsonl --launch   # trains, then scores base vs tuned
uv run --extra sdk python train.py --file ../train.jsonl --launch
```

`train.validation_fraction` of the examples is held out for a test loss after every
`train.eval_every` steps and the last; the spec's holdout cases are then sampled from base and
tuned and scored. A chat row with no `trainable` flags trains its last assistant reply.
`--base-model` (a Fireworks base model `train.py` knows the tokenizer of) and `--tokenizer` (its
Hugging Face repo, for any other) override the spec, as a training task's `metadata.training`
does. The run is promoted to `accounts/<account>/models/prompt-router-<training id>`. `training/out/runs/<training id>.json` records the run, its test losses and scores.

## 5. Prompt the trained model

Every model, base or trained, is prompted the way it was trained: the agent's system prompt from
`agents/agent.yaml`, then the prompt to classify, at temperature 0. The reply is the routing
object. Run these from `training/`:

```bash
SYSTEM=$(uv run python -c "import yaml; print(yaml.safe_load(open('../agents/agent.yaml'))['system_instructions']['content'].rstrip())")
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
