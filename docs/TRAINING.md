# Training: a platform capability

Status: proposal for design review. Nothing here is built. It adds an API surface, a vendor class
and a credential path, all of which this platform's rules escalate to review. Once agreed, it
belongs in `introspection-cloud/docs/design/`. This repository is the worked example it describes.

## What the owner sees

**Training** sits in the project navigation beside **Datasets** and **Judges**:

- **Datasets** are annotation labels: which spans are examples.
- **Judges** say whether a reply is good.
- **Training** turns datasets into a model and proves the model with the same evals and judges.

The page has three parts:

1. **Providers.** Connect Fireworks, Tinker or another provider with its key. They work like LLM
   providers.
2. **Training specs.** How labelled conversations become rows: which datasets, how labels map to
   the target, and which method and base model.
3. **Runs.** Each run is an artifact: the data it saw, where it trained, what came out, and how the
   result scored against the base model.

## The model

```
training provider (CP, project)      endpoint of kind `training`: Fireworks, Tinker, ...
        │ used by
training spec (recipe git)           training/<name>.yaml: datasets → rows → method
        │ run as
training run (DP, project)           the artifact: snapshot, provider job, model, scores
        │ produces
trained model (CP)                   an `llm` endpoint + catalog entry a runtime or experiment arm uses
```

### 1. Training provider: an endpoint of kind `training`

LLM providers are already `endpoints` rows: `kind: llm`, a host, headers that reference a
credential, an optional `verify_path`. A training provider is the same row with
`kind: training` and a `provider` discriminator. It needs no new table and no new secret path:

```python
Endpoint(
    name="Fireworks",
    kind="training",
    provider="fireworks",                       # fireworks | tinker
    host="api.fireworks.ai",
    headers={"Authorization": "Bearer ${FIREWORKS_API_KEY}"},   # a /v1/credentials reference
    verify_path="/v1/accounts",                 # proves the key on create
    runtime_id=None,                            # project-wide
)
```

**Why an endpoint and not a connector.** The owner thinks of it as a model provider, and both
kinds need the same three things:
- a host,
- a key added at the egress,
- verification.

A static connector, the earlier draft, would also work but would put training under integrations,
not models.

**Connecting a provider:**
- **Fireworks** has service accounts and no OAuth for third-party apps, so it is a
  service-account key in a credential. The key's account is the training account: serverless
  training rejects a key that reaches more than one account.
- **Tinker** is a key the same way. The Fireworks SDK is Tinker-shaped (`forward_backward`,
  `optim_step`, `save_weights_for_sampler`), so one training loop drives either, and
  `provider` only selects the service URL and the auth. Tinker setup:
  <https://tinker-docs.thinkingmachines.ai/tinker/quickstart/>.

**Using it through the API:** `POST /v1/endpoints {kind: "training", ...}`, and the same through
`introspection endpoints create --kind training`. No new route family is needed for the provider.

### 2. Training spec: versioned with the Recipe

A spec is a file in the Recipe repository, `training/<name>.yaml`, just as judges are
`judges/*.yaml`. It is reviewed in the same pull request as the agent it trains, and the platform
keeps only its operational state (enabled, provider, last run) keyed by `definition_hash`, as
`judges` does. This repository's `training/config.yaml` is the first one:

| Section | Says |
| --- | --- |
| `agent` | Which agent's system prompt the rows carry, so data and Recipe cannot drift |
| `schema` | The target the model answers with: fields, types, values, key order |
| `fields` | Label → field value: `complexity-3` sets `complexity: 3`, `needs-math` sets `math: true` |
| `verdicts` | Which labels mean correct, wrong, corrected, unreviewed |
| `derive` | Fields computed from others (`route`), and fix or drop on mismatch |
| `select` | Datasets to include and exclude, where each target comes from, the eval holdout |
| `output` | Row format (`chat_messages`), split, preference pairs |
| `train` | Method (`sft`, `dpo`, `rl`), provider endpoint, base model, hyperparameters |

**The label mapping is the bridge to datasets.** Every label it names is a tag in the project's
annotation catalogue. A reviewer who labels a span `complexity-2` and `router-corrected` on the
Datasets page has written a training row, with no export step in between.

### 3. Training run: the artifact

A new tenant-scoped Data Plane resource, `training_runs`. A run is what the owner keeps, compares
and promotes, and it records enough to reproduce itself:

| Field | Holds |
| --- | --- |
| `id`, `org_id`, `project_id` | identity |
| `spec` | `{recipe_git_commit_sha, path, definition_hash}` |
| `provider_endpoint_id`, `method`, `base_model` | where and how it trained |
| `files` | ids of the run's files in `/v1/files` (below); the row never holds data itself |
| `counts` | rows per split, per verdict, per target source, skipped and why |
| `status` | `pending`, `building`, `training`, `promoting`, `evaluating`, `succeeded`, `failed`, `cancelled` |
| `task_id` | the task that executes it |
| `provider_ref` | the provider's session or job id, and checkpoint names |
| `model_endpoint_id` | the trained model, once promoted |
| `scores` | the headline only (base vs tuned pass rate); the per-case results are a file |
| `created_at`, `updated_at`, `deleted_at` | as every table |

**Everything a run stores is a file in the Files API.** The row is state and pointers. Each file
carries metadata naming the run (`training_run_id`, `kind`), so `GET /v1/files?metadata=training_run_id:<id>`
lists a run's artifacts, and the files' own retention and deletion apply:

| `kind` | Written by | Holds |
| --- | --- | --- |
| `snapshot` | build | each example's `(trace_id, span_id, labels hash)` and its target: the run's exact data |
| `dataset` | build | the rendered rows: `train.jsonl`, `validation.jsonl`, `preference.jsonl` |
| `metrics` | train | one JSON line per step: loss and provider metrics |
| `checkpoints` | train | each provider checkpoint path and name, for resume and promotion |
| `eval` | evaluate | per-case, per-field results for the base and tuned models |
| `weights` | export, optional | weights the owner asked to keep on the platform (Hugging Face format) |

A checksum of each file goes on the row next to its id, so a run proves which bytes it trained on.

It follows the platform's CRUD rules:
- **Routes:** `GET/POST /v1/training-runs`, `GET/PATCH/DELETE /v1/training-runs/{id}`, and
  `/cancel` as the one lifecycle verb.
- **Execution:** `POST` records intent and kicks a task, which does everything fallible. No
  `/train` or `/promote` verbs.

### 4. Execution: a Restate workflow per run, one adapter per provider

Training is external, long and fallible, so it never runs on the request. `POST /v1/training-runs`
validates the spec, writes the row as `pending` and one-way `.send()`s the `training_run` workflow,
keyed by the run id. That workflow uses the provider's own SDK to create and drive the
provider-side training resource, and it updates the row as it goes.

```
POST /v1/training-runs ──► training_runs row (pending) ──.send()──► training_run[run_id]  (DP worker)
                                                                     │
  1 build      process   sandbox task: annotations → files            │ status: building
  2 open       ctx.run   adapter.open(spec)  → provider session id   │ status: training
  3 train      ctx.run   adapter.step(batch) per step, journaled;    │ provider_ref, step
                         adapter.checkpoint() every N steps          │
  4 promote    ctx.run   adapter.export() → model + `llm` endpoint   │ status: promoting
  5 evaluate   ctx.run   holdout suite: base vs tuned                │ status: evaluating, scores
  6 close      ctx.run   adapter.close(outcome)                      ▼ status: succeeded / failed
```

**One interface, two SDKs.** Fireworks' `fireworks.training.sdk` and Thinking Machines' `tinker`
expose the same training surface:

| | Fireworks | Tinker |
| --- | --- | --- |
| entry | `FiretitanServiceClient(base_url=…/training/v1/serverless)` | `tinker.ServiceClient()` |
| open | `create_lora_training_client(base_model, rank)` | `create_lora_training_client(base_model, rank).result()` |
| step | `forward_backward(datums, "cross_entropy")`, `optim_step(AdamParams)` | the same |
| resume point | `save_state(name)` | `save_state(name)` |
| export | `save_weights_for_sampler(name)`, then `FireworksClient.promote_session_checkpoint` → a deployable model | `save_weights_for_sampler(name)` → a `tinker://` path; `save_weights_external` for Hugging Face format |
| close | delete the training session | `close("success" \| "errored")` |

The worker therefore holds one loop and a small adapter per provider:

```python
class TrainingAdapter(Protocol):
    def open(self, spec: TrainingSpec) -> ProviderSession: ...                  # session id, tokenizer
    def step(self, session: ProviderSession, batch: list[Datum]) -> StepMetrics: ...
    def checkpoint(self, session: ProviderSession, name: str) -> str: ...        # resumable path
    def resume(self, spec: TrainingSpec, path: str) -> ProviderSession: ...
    def export(self, session: ProviderSession, name: str) -> TrainedModel: ...   # model id + serving base URL
    def close(self, session: ProviderSession, outcome: RunOutcome) -> None: ...
```

- **The adapter is picked by the provider endpoint's `provider` field.** A third provider with the
  same surface is one more adapter, with no schema change.
- **Preprocessing runs in a sandbox, as observation synthesis does.** Step 1 dispatches a
  `process` task (`kind: process`, a baked script, `script_ref: training-build`). That task reads
  the annotations under the spec, renders each row with the base model's chat template, weights
  only the reply tokens, and writes the `snapshot` and `dataset` files. The worker itself never
  parses conversation content. The tokenized rows are provider-free, so the same files feed either
  adapter, the way `router_training/tinker_sft.py` builds its `Datum`s.
- **Retries and resumes are safe:**
  - A retried step re-runs only from the last journaled step.
  - A restarted workflow resumes from the last `checkpoint` path in its state, never from step 0.
  - The provider session id is journaled before the first step, so a replay never opens a
    second, billable session.
- **The key never reaches the worker's memory.** The worker calls the provider host through the
  egress gateway, which adds the credential from the provider endpoint, as it does for an `llm`
  endpoint. The SDK is constructed with a placeholder key. No vendor credential is stored on the
  Data Plane.
- **The tokenizer** comes from the provider (`training_client.get_tokenizer()` on Tinker) or from
  a Hugging Face mirror baked into the worker image, never fetched ad hoc.
- **Cancellation:** `/cancel` sets the row to `cancelling`, and the workflow reads it between
  steps, saves a checkpoint and closes the provider session.
- **Adoption stays the owner's step.** The workflow ends at `succeeded` with the trained model's
  endpoint and scores. Pointing a runtime's `ai.model` at it, or starting an experiment with base
  and tuned arms scored by the Recipe's judges, is something the owner chooses.

This repository's `training/router_training` is the same loop run by hand: `build_dataset` is
step 1, and `train` with `provider: fireworks` or `provider: tinker` is steps 2–4.

## Open questions for review

- **What may leave.** Sending conversation content to a training provider is a new data flow,
  beyond the inference provider that already saw it. Is it per-org opt-in? Is it restricted to
  datasets the owner marks trainable? Which data class may a snapshot hold
  (`sensitive-data.md`)?
- **Who the build reads as.** The member who started the run, or a service identity limited to
  the spec's datasets?
- **Where specs live when there is no Recipe.** A dataset-only spec stored on the tag, or always
  in git?
- **RL.** Does a judge become a reward function directly? This classifier's reward is a field-level
  exact match, the same check as its eval.
- **Cost and quotas.** The run shows the provider's plan and price before launch, as the
  cookbook's `plan` does. Who may launch a billable run?
