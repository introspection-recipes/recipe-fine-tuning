# prompt-router

A toy Recipe whose conversations become a fine-tuning dataset. The agent reads one prompt and answers
with one JSON object saying whether a small or a big model should serve it. You chat with it, annotate
its replies, and build a `{"messages": [...]}` file in the same shape as the cookbook's prompt-router
example that Muse Glimmer 30B was trained on.

```
agents/agent.yaml        the classifier: no tools, its system prompt is the dataset's
judges/routing-answer.yaml   online judge: one valid object whose route follows its own fields
prompts/route-a-prompt.md    a starter prompt for chat
training/router.yaml     how labels map to the target and which spans become training rows
scripts/                 send, label, build, train (ignored by the Recipe)
```

## 1. Run it

```bash
introspection runtimes create                  # reads .introspection/prompt-router.yaml
introspection tasks create -r prompt-router -e development --prompt "Prove that sqrt(2) is irrational"
introspection conversations get <task-id>
```

Or chat with it in the console, which offers `prompts/route-a-prompt.md` as a suggestion.

## 2. Send a batch

```bash
uv run --with pyyaml scripts/send.py --data train.jsonl -r prompt-router -e development --limit 50
```

Each prompt is one task tagged `batch:<id>`. The manifest in `out/batches/<id>.jsonl` keeps the
expected answer locally. It never goes into the task, because a task's metadata is readable inside
the sandbox. A `{"prompt": "..."}` file without answers works too.

## 3. Annotate

```bash
uv run --with pyyaml scripts/label.py --create-tags          # once: adds the labels to the project
uv run --with pyyaml scripts/label.py out/batches/<id>.jsonl
```

Each reply's chat span gets a verdict label and the field labels of the right answer, through
`introspection annotations create`:

| Label | Means |
| --- | --- |
| `router-correct` | the reply matches the expected answer |
| `router-wrong` | it does not; a comment names the fields that differ |
| `router-needs-review` | no expected answer: a person sets the field labels and `router-corrected` |
| `complexity-1`…`complexity-5`, `needs-math`, `needs-code`, `needs-reasoning`, `route-small`, `route-big` | the target, one field per label |

Every label is a dataset on the console's Datasets page, so `router-wrong` is the review queue. A
person fixes a reply by changing its field labels, in the console or with:

```bash
introspection annotations create --trace-id <t> --span-id <s> \
  --label router-corrected --label complexity-3 --label needs-math --label needs-reasoning --label route-big
```

`route-*` may be left off: `derive.route` in `training/router.yaml` computes it from the other fields.
In all 600 example rows, the route is "small model" exactly when complexity is 1 or 2 and neither
math nor code is needed.

## 4. Build the dataset

```bash
uv run --with pyyaml scripts/build_dataset.py out/batches/*.jsonl
```

This exports the batches' conversations with their annotations (`introspection conversations export
--ids-file … --include annotations`). It keeps the spans `select` names and assembles each target
from its field labels, or takes the reply itself when it is `router-correct`. It writes:

- `out/train.jsonl` and `out/validation.jsonl`, split by conversation;
- `out/preference.jsonl`, with the wrong reply as the rejected answer, for DPO;
- `out/stats.json`.

The system prompt comes from `agents/agent.yaml`, so the data and the Recipe cannot drift apart.

`scripts/selftest.py --data train.jsonl` runs steps 3 and 4 offline. It fakes the export, corrupts
a quarter of the replies, and checks that the build returns the original file byte for byte.

## 5. Train

```bash
export FIREWORKS_API_KEY=...            # a service-account key
export FIREWORKS_COOKBOOK=~/src/cookbook  # git clone https://github.com/fw-ai-external/cookbook && pip install -e cookbook/training
scripts/train.sh prepare                # free and local: validates and renders, prints a run id
scripts/train.sh launch <run-id>        # billable: serverless LoRA SFT on Muse Glimmer 30B
```

`prepare` downloads the Glimmer tokenizer from Hugging Face. Glimmer LoRA SFT is free only for jobs
started before 2026-12-01 00:00 Pacific time.
