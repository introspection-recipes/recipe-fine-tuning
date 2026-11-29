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

```bash
export FIREWORKS_API_KEY=...                   # a Fireworks service-account key
uv run --extra fireworks python -m router_training.train prepare            # free: validates, prints a run id
uv run --extra fireworks python -m router_training.train launch <run-id>    # billable
```

`prepare` mints the run's training id (a UUIDv7) and records it in `training/out/runs/<id>.json`.
The same id names the run on the provider's side: the Fireworks model `muse-starter-sl-<id>`, and
`introspection_training_id` in Tinker's `user_metadata`. Pass `--training-id <id>` to `sample` to
tag its sampling session too.

`train.provider` in `training/prompt-router.yaml` picks the provider:

- **Fireworks** runs through the cookbook's Muse Glimmer serverless starter.
- **Tinker** ([SDK](https://github.com/thinking-machines-lab/tinker)) runs `router_training/tinker_sft.py`,
  a LoRA SFT loop that trains only the reply tokens:
  `TINKER_API_KEY=... uv run --extra tinker python -m router_training.train launch <name>`.
  It is untested against the live service.

Then score base against tuned on the 30 held-out prompts (`training/out/holdout.jsonl`), with no
deployment. Each run writes one prediction per line and prints exact-match and per-field accuracy:

```bash
uv run --extra fireworks python -m router_training.sample                                     # base
uv run --extra fireworks python -m router_training.sample --model accounts/<a>/models/<adapter> # tuned
```

`prepare` downloads the Glimmer tokenizer from Hugging Face. Glimmer LoRA SFT is free only for jobs
started before 2026-12-01 00:00 Pacific time.
