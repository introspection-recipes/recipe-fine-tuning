# Proposal: a Fireworks integration for training on annotated conversations

Status: draft for design review. Nothing here is implemented. It adds a vendor and a credential path,
so it needs the design constraints in `docs/design/security-architecture.md` and the data classes in
`sensitive-data.md` before any code.

## What a customer does

1. Adds Fireworks to the org with a **service-account API key**. Fireworks has service accounts but no
   OAuth for third-party apps, so a stored key is the only option. A scoped service account is the
   right thing to ask for.
2. Labels conversations. Labels are already datasets (the Datasets page reads `/v1/tags`).
3. Starts a training run from a dataset and a training config like `training/router.yaml`.
4. Gets back a model, served as a BYOK model, that a Runtime or an experiment arm can use.

## How it fits what exists

**The credential is a static connector, not a new table.** `ConnectorTemplate` already has a
`static` (API-key) provider, Stripe. Fireworks is one more entry in the same catalog:

```python
"fireworks": ConnectorTemplate(
    slug="fireworks",
    name="Fireworks",
    provider="fireworks",
    auth_mode=ConnectorAuthMode.STATIC,
    api_hosts=["api.fireworks.ai"],
),
```

That also needs a `CONNECTOR_CREDENTIAL_HOSTS["fireworks"]` entry so the egress adds the key to
requests for `api.fireworks.ai`. The key sits encrypted on the Control Plane like every connection
token. It is the customer's own key, never a platform-owned one on a Data Plane.

**Training runs as a task, not a new route.** A training run is fallible, long, external work, so
under the repository's rules it is a task executed in a sandbox, not an `/v1/.../train` action:

- A trainer Recipe (or a `process` script) runs `build_dataset.py` against its own project's
  annotations, then the Fireworks cookbook loop.
- The data never leaves the Data Plane except as the tokenized batches the Training API takes. No
  Fireworks dataset resource is created; Fireworks has retired those.
- The key never enters the sandbox. The egress adds it to `api.fireworks.ai` requests, and the SDK
  runs with a placeholder `FIREWORKS_API_KEY`, the same way this session reached Fireworks.
- The tokenizer comes from Hugging Face, so the session needs `huggingface.co`, declared the
  sanctioned way (an endpoint, or a mirror baked into the image), never worked around.
- Run progress and the promoted model id go on the task row. Checkpoints stay on Fireworks.

**Serving reuses BYOK.** A promoted LoRA becomes an `endpoints` row of kind `llm` at
`https://api.fireworks.ai/inference/v1`, either serverless (Specialized Model Inference) or a
deployment. A Runtime's `ai.model` names it. An experiment with the base and tuned models as arms,
scored by the same judges, decides whether it ships.

## Open questions for review

- **Does the training sandbox read annotations as the member who started it?** The access model of a
  task that exports labelled conversations off-platform needs a decision.
- **What may leave.** Sending conversation content to a training vendor is a new data flow, unlike
  inference, where a provider already sees the content. Is it per-org opt-in? Is it limited to
  labels the org marks trainable?
- **Where the training config lives.** In the trainer Recipe, versioned in git like judges, or on
  the dataset (tag) itself?
- **RL.** The same rail runs GRPO through the cookbook, with a reward from field-level exact match
  (this classifier) or from the Recipe's judges. Do judges become reward functions directly?
