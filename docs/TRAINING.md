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

**One key, two kinds.** Fireworks trains and serves on the same host with the same key, but an
endpoint row has one kind, so a provider used for both is one credential referenced by two rows:

| Row | Host | Used by | Through |
| --- | --- | --- | --- |
| `FIREWORKS_API_KEY` in `/v1/credentials` | | both rows; stored and rotated once | |
| `kind: training` | `api.fireworks.ai` | training runs and evaluation sampling | the process sandbox's egress |
| `kind: llm` | `api.fireworks.ai` | agents chatting with a base or trained model | the runtime's egress |

Each surface sees only its own kind. A project can train on Fireworks without its agents being
allowed to call Fireworks, and the reverse. Tinker takes both rows too: its OpenAI-compatible API serves a trained `tinker://` checkpoint, on
its own host.

### 2. Training spec: versioned with the Recipe

A spec is a file in the Recipe, `training/<name>.yaml`, just as judges are `judges/*.yaml`. It ships
with the Recipe; only the tooling beside it is left out by `.recipeignore`. It is reviewed in the same pull request as the agent it trains, and the platform
keeps only its operational state (enabled, provider, last run) keyed by `definition_hash`, as
`judges` does. This repository's `training/prompt-router.yaml` is the first one:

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
| `task_id` | the process task that executes it |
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

### 4. Execution: Restate orchestrates, a `runtime-process` sandbox does the work

Training is external, long and fallible, so it never runs on the request. It also never runs in the
Restate worker: the workflow touches no conversation data and holds no provider key. It starts one
sandbox and records what the sandbox reports.

```
POST /v1/training-runs ─► training_runs row (pending) ─.send()─► training_run[run_id]   Restate, DP worker
                                                                    │ 1 create the process task, journaled once
                                                                    │ 2 await its RESULT, set status from progress
                                                                    │ 3 write file ids, model endpoint, scores to the row
                                                                    ▼
                                  process task: runtime-process image, script_ref "training-run"
                                    build (optional)  read annotations via the DP API → snapshot + dataset files
                                    train             provider SDK over the egress → metrics + checkpoints files
                                    export            sampler weights → provider model; RESULT names it
                                    evaluate          batch-sample base and tuned on the holdout → eval file
```

**The sandbox is the existing process runtime.** `runtime-process` runs a baked script by
`script_ref` with a `ScriptContext`:
- **Data:** a script reads platform data through the Data Plane API under the sandbox's locator
  token and never holds database credentials.
- **Providers:** it reaches a model provider through the sandbox egress, which exchanges the
  locator and adds the provider credential.

Training is one more baked script, `training-run`, in an image variant with both providers' SDKs
preinstalled: `fireworks-ai[training]` and `tinker`. No new API surface or runtime kind is needed.

**Keys go through the egress, scoped to the run's project.** The script builds the SDK client
with a placeholder key and sends provider traffic through `INTROSPECTION_EGRESS_URL`. For that
session, the egress adds the credential of the `training` endpoint the run names:
- Fireworks: `api.fireworks.ai`.
- Tinker: its API host.

The key exists only in the Control Plane's credential store and in the egress for that one session.
The sandbox, the script and the worker never see it.

**Preprocessing is optional.** A spec either builds or points at a dataset that already exists:

| Spec says | The script |
| --- | --- |
| `select:` (labels, mapping, holdout) | builds: reads the annotations and spans through the DP API, writes the `snapshot` and `dataset` files |
| `dataset_file_id:` | skips the build and trains on that file from the Files API, as uploaded or from an earlier run |

**One loop, one adapter per provider.** Fireworks' `fireworks.training.sdk` and Thinking Machines'
`tinker` expose the same training surface. The script holds one loop over a small adapter, picked by
the `training` endpoint's `provider`:

| | Fireworks | Tinker |
| --- | --- | --- |
| entry | `FiretitanServiceClient(base_url=…/training/v1/serverless)` | `tinker.ServiceClient()` |
| open | `create_lora_training_client(base_model, rank)` | `create_lora_training_client(base_model, rank).result()` |
| step | `forward_backward(datums, "cross_entropy")`, `optim_step(AdamParams)` | the same |
| resume point | `save_state(name)` | `save_state(name)` |
| export | `save_weights_for_sampler(name)`, then `promote_session_checkpoint` → a deployable model | `save_weights_for_sampler(name)` → a `tinker://` path |
| close | delete the training session | `close("success" \| "errored")` |

```python
class TrainingAdapter(Protocol):
    def open(self, spec: TrainingSpec) -> ProviderSession: ...
    def step(self, session: ProviderSession, batch: list[Datum]) -> StepMetrics: ...
    def checkpoint(self, session: ProviderSession, name: str) -> str: ...
    def resume(self, spec: TrainingSpec, path: str) -> ProviderSession: ...
    def export(self, session: ProviderSession, name: str) -> TrainedModel: ...
    def sampler(self, model: TrainedModel | None) -> Sampler: ...   # None: the base model
    def close(self, session: ProviderSession, outcome: RunOutcome) -> None: ...
```

**Evaluation needs no deployment.** Both providers sample trained weights directly:
- **Fireworks:** load the promoted adapter into a LoRA session, `save_weights_for_sampler`, then
  sample that snapshot.
- **Tinker:** `create_sampling_client(model_path=…)`.

The two cookbooks share one renderer API (`build_generation_prompt`, `parse_response`,
`get_stop_sequences`), so one loop does the work:
1. Render the holdout's prompts.
2. Sample at temperature 0 with the base model and with the tuned one.
3. Parse each reply and score it against the reference, field by field.

That loop writes the `eval` file and the row's headline scores. It is billed per sampled token,
and no endpoint exists until the owner adopts the model. `training/train.py`'s scoring is this
loop.

Rows are rendered once, with the base model's chat template and only the reply tokens weighted,
so the same `dataset` file feeds either adapter. introspection-transform's `train()`, which
`training/train.py` in this repository calls, is that loop for both.

**Retries resume, never restart.** The script appends each checkpoint path to the run's
`checkpoints` file as it saves it. A process task the workflow retries reads that file and resumes
from the last checkpoint, never from step 0. The provider session id goes in the same file before
the first step, so a retry never opens a second, billable session.

**Restate's part is small and journaled:**
1. Create the process task, once.
2. Wait for its RESULT.
3. Write the outcome to the row.

`/cancel` sets the row to `cancelling`. The script reads that between steps, saves a checkpoint and
closes the provider session.

**Adoption stays the owner's step.** The run ends at `succeeded` with the trained model and its
scores. Registering the model as an `llm` endpoint, pointing a runtime's `ai.model` at it, or
starting an experiment with base and tuned arms scored by the Recipe's judges is something the
owner chooses.

This repository's `training/train.py` is the same script run by hand: it builds examples from a
conversations export through the spec's `target.script` and introspection-transform's
`span_to_example`, then trains and evaluates with introspection-transform's `train()` and `sample()`.

## Serving the trained model: the agent routes to it once it is ready

The owner never edits the agent to adopt a model. The agent names its base model, and the platform
routes it to the tuned model once that model can serve:

```yaml
# agents/agent.yaml: unchanged by training
ai:
  model: fireworks/accounts/fireworks/models/muse-glimmer-30b
```

A succeeded run whose model has been **adopted** for a runtime and environment adds a model route:
`fireworks/accounts/fireworks/models/muse-glimmer-30b` becomes
`fireworks/accounts/<account>/models/prompt-router-<training id>`. The route is resolved into the
spawn context, so the next session uses the tuned model and the agent YAML still names its base.
The route switches on only when the provider says the model is servable. Until then, and after
the owner removes it, the agent runs on the base model.

What exists, what was checked, and what is missing:

| Piece | State |
| --- | --- |
| Pi's `fireworks` provider: OpenAI-compatible chat at `api.fireworks.ai/inference/v1`, keyed by `FIREWORKS_API_KEY` | built into Pi. **Checked:** this Recipe, switched to `fireworks/accounts/fireworks/models/glm-5p3-flash`, answered three prompts through `introspection local` |
| Reaching `api.fireworks.ai` from a sandbox | BYOK: an `llm` endpoint for the host, plus a `FIREWORKS_API_KEY` credential variable the sandbox gets as a placeholder, which the egress swaps for the key. **Unchecked on a runtime** |
| A model id Pi's catalog does not list (`muse-glimmer-30b`, any trained model) | **missing.** `buildModel` throws `Unknown Pi model`. Resolve an unlisted `fireworks/accounts/<a>/models/<m>` by cloning Fireworks' `openai-completions` template, with context length and price from the trained-model record |
| The model can serve | **a provider step.** A Fireworks LoRA add-on needs a deployment, or serverless Specialized Model Inference where its base supports it. Glimmer 30B has `supportsServerless: false`, so a trained Glimmer adapter is `READY` but answers 404 until deployed |
| Managed (gateway) mode | **missing.** `llm-proxy` has no Fireworks backend and `MANAGED_LLM_PROVIDERS` no `FIREWORKS_API_KEY`. BYOK needs neither |
| Tinker | **serves without a deployment.** Tinker's OpenAI-compatible API takes a `tinker://` sampler path as the model name (`https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1`; production needs waitlist access). **Checked:** a trained Inkling 2 Mini checkpoint answered a held-out prompt with the right routing object. An agent would reach it as an OpenAI-compatible `llm` endpoint for that host |

## Correlation: one id, both directions

A run's id, the UUIDv7 of its `training_runs` row, is stamped on every object the provider creates
for it. Both directions then resolve without a lookup table: from a row, find the provider's
objects; from a provider's console or bill, find the run.

| Provider object | Fireworks | Tinker |
| --- | --- | --- |
| session | `FiretitanServiceClient(user_metadata=…)`, display name `… <id>` | `ServiceClient(user_metadata=…, display_name="introspection <id>")` |
| training run | `create_lora_training_client(user_metadata=…)` | `create_lora_training_client(user_metadata=…)` |
| checkpoint | its name is at most 17 characters, so no id: it is found through its session | `save_state` / `save_weights_for_sampler(user_metadata=…)` |
| trained model | **the id is in the name**: `<prefix>-<id>`, within the 63-character limit, since promotion takes no metadata; `PATCH …/models/{id}` sets its `description` to the run's URL | the `tinker://` sampler path, recorded on the row |
| evaluation sampling | the same `user_metadata` plus `purpose: evaluate` | the same |

The metadata key is `introspection_training_id`, and it holds only that opaque id. No org, project,
member or dataset name is sent: the id is enough to find the run, and nothing about the tenant
reaches the provider.

The other direction is the row's `provider_ref` (the provider's session, run and model ids, and
each checkpoint path) plus the `checkpoints` file. A provider object without the id is not one of
ours, so cleanup and cost attribution can match on it.

This repository does this already. `training/train.py`:
- mints the id;
- names the Fireworks model `prompt-router-<id>`;
- puts it in Tinker's `user_metadata`;
- writes `training/out/runs/<id>.json` with the provider's ids.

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
