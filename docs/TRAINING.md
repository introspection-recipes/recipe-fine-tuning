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
| `snapshot_file_id`, `snapshot_sha256` | the exact rows: a file in `/v1/files` listing each example's `(trace_id, span_id, labels hash)` and the built JSONL |
| `counts` | rows per split, per verdict, per target source, skipped and why |
| `status` | `pending`, `building`, `training`, `promoting`, `evaluating`, `succeeded`, `failed`, `cancelled` |
| `task_id` | the task that executes it |
| `provider_ref` | the provider's session or job id, and checkpoint names |
| `model_endpoint_id` | the trained model, once promoted |
| `scores` | base vs tuned on the spec's holdout eval suite, per field |
| `created_at`, `updated_at`, `deleted_at` | as every table |

It follows the platform's CRUD rules:
- **Routes:** `GET/POST /v1/training-runs`, `GET/PATCH/DELETE /v1/training-runs/{id}`, and
  `/cancel` as the one lifecycle verb.
- **Execution:** `POST` records intent and kicks a task, which does everything fallible. No
  `/train` or `/promote` verbs.

### 4. Execution: a task, never the request

Training is external, long and fallible, so it runs where such work runs: a Restate handler that
dispatches a sandbox task.

1. **Build.** Read the project's annotations under the spec, write the snapshot file, and stamp
   `counts`. Below a minimum row count or with any class missing, fail with the counts.
2. **Train.** Run the Tinker-shaped loop against the provider's training API.
   - The key is added at the egress for the provider host and never enters the sandbox; the
     SDK runs with a placeholder key.
   - Only tokenized batches leave, and no provider-side dataset is created; Fireworks has retired
     those.
   - The tokenizer host, `huggingface.co` or a mirror, is declared for the session, never worked
     around.
3. **Promote.** Turn the final sampler checkpoint into a provider model and register an `llm`
   endpoint for it, serverless or deployed.
4. **Evaluate.** Run the spec's holdout suite against the base and tuned models, here
   `evals/vitest/route-held-out`, and write `scores`. A run that scores below the base model
   says so; it is not hidden.
5. **Adopt.** Adopting is the owner's step, never automatic: point a runtime's `ai.model` at the
   new endpoint, or start an experiment with base and tuned arms scored by the Recipe's judges.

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
