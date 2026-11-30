# The Introspection training format

Status: proposal, part of [TRAINING.md](TRAINING.md). One JSON Lines format that the dataset export
produces, the optional preprocessing transforms, and every training provider consumes. Both Fireworks
and Tinker read it without a provider-specific export.

```
GET /v1/annotations?label=…&format=training      the dataset export, as this format
        │
        ▼  optional: the spec's label → target mapping, selection, split (same format in, same out)
        │
        ▼  the provider adapter, in the process sandbox: render with the base model's template, tokenize
   Fireworks  /  Tinker
```

## Why a new representation, not the existing ones

- **Synthesis reads ClickHouse in the worker.** Its `prepare` runs inside the worker. Moving it into
  the sandbox is parked because it needs a decrypted read route, and a training run needs exactly
  that route. A training export over the existing dataset export is it, under the sandbox's
  locator token and the reader's own access rule.
- **The annotations export is span-shaped.** `/v1/annotations?format=jsonl&include=span` returns
  one GenAI span per example: the annotated call's turn-local input window and its output. That is
  enough for one-turn data like this router, but not for a multi-turn example, which needs the
  conversation up to that call.
- **The trajectory export has no system role.** It already flattens a conversation into
  user/reasoning/assistant/tool records, but it folds system instructions into a leading user
  record ("trajectory v1 has no system record"). Training on that teaches the model the wrong
  role.

So `format=training` reuses the trajectory builder for the history, keeps the system instructions as
a `system` message, and marks which reply is the example.

## One line, one example

```jsonc
{
  "messages": [
    {"role": "system", "content": "You are a prompt-routing classifier…", "trainable": false},
    {"role": "user", "content": "Prove that sqrt(2) is irrational", "trainable": false},
    {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "A proof: math and reasoning."},
        {"type": "text", "text": "{\"complexity\": 3, \"math\": true, \"code\": false, \"reasoning\": true, \"route\": \"big model\"}"}
      ], "trainable": true}
  ],
  "tools": [],
  "rejected": [
    {"role": "assistant", "content": "{\"complexity\": 1, \"math\": false, \"code\": false, \"reasoning\": false, \"route\": \"small model\"}"}
  ],
  "metadata": {
    "format": "introspection.training/v1",
    "source": {"conversation_id": "…", "trace_id": "…", "span_id": "…", "turn": 1},
    "labels": ["router-wrong", "complexity-3", "needs-math", "needs-reasoning", "route-big"],
    "model": "openai/gpt-5.4-mini",
    "runtime_id": "…",
    "recipe_git_commit_sha": "…",
    "target": "field_labels"
  }
}
```

| Key | Holds | Rule |
| --- | --- | --- |
| `messages` | the conversation up to and including the example | OpenAI chat roles: `system`, `user`, `assistant`, `tool` |
| `messages[].content` | a string, or parts | `{"type":"text","text"}` and `{"type":"thinking","thinking"}`; both providers read these parts |
| `messages[].tool_calls` | an assistant's calls | `[{"id","type":"function","function":{"name","arguments"}}]`, with `arguments` a JSON string |
| `messages[].tool_call_id` | on `tool` messages | pairs a result with its call |
| `messages[].trainable` | on **every** message | `true` only on the example's reply. Tinker requires it on every message once any has it, and Fireworks reads it (wins over `weight`) |
| `tools` | the function definitions the agent had | OpenAI function schema, from `gen_ai.tool.definitions` |
| `rejected` | optional: a worse completion for the same prompt | replaces the trailing `trainable` messages to make a preference pair |
| `metadata` | lineage and labels | never sent to a provider; the adapter strips it |

**From a conversation:**

| Source | Becomes |
| --- | --- |
| `gen_ai.system_instructions` | one leading `system` message, never a `user` one |
| trajectory `user` | `user` |
| trajectory `reasoning` | a `thinking` part on the next `assistant` message |
| trajectory `assistant` (prose) | `assistant` text |
| trajectory `assistant` (`tool_calls[].args`) | `tool_calls[].function.arguments` |
| trajectory `tool` (`ok: false` too) | `tool`, the error kept as content |
| the annotated span's output | the last `assistant` message, `trainable: true` |
| the span's annotation | `metadata.labels`, and comments with `include=comments` |

Everything after the annotated span is dropped: an example ends at its reply.

## The adapters

The adapter in the process sandbox is the only provider-specific code. It strips `metadata`,
renders with the base model's chat template, and weights the tokens of `trainable` messages.

| Method | Fireworks (`fireworks.training.sdk`) | Tinker (`tinker`, `tinker_cookbook`) |
| --- | --- | --- |
| SFT | the line minus `metadata` and `rejected` is a Fireworks SFT row as is | `messages` with `trainable` is `TrainOnWhat.CUSTOMIZED` |
| DPO | `{"chosen": {"messages": prompt + reply}, "rejected": {"messages": prompt + rejected}}` | `LabeledComparison(Comparison(prompt, reply, rejected), label="A")` |
| RL | `messages` minus the trainable reply is the prompt; the spec's verifier or judge is the reward | the same |

Here, "prompt" is every message before the first `trainable` one.

## What the optional preprocessing may do

The spec's transform takes this format and returns it:
- **Target:** rewrites the trainable reply from labels, for example `complexity-3` and `needs-math`
  into the routing JSON.
- **Pairs:** moves a wrong reply into `rejected`.
- **Filtering:** drops examples, splits by `metadata.source.conversation_id`, and removes the eval
  holdout.

Because input and output have the same shape, a run can train on the raw export, a transformed
file, or a file the owner uploaded, and the adapters never change.

## Where it is built

- **Export.** `format=training` is a representation of `GET /v1/annotations`, the dataset export
  the console already downloads, chosen by `format=` or
  `Accept: application/vnd.introspection.training+jsonl;version=1`. It is a new media type, not a
  new route, but it changes the API surface, so it goes to design review with the rest of Training.
- **Access.** It reads under the same rule as `include=span`: the conversations read scope, and
  only the examples the caller may read.
- **Until it exists.** This repository's introspection-transform's `span_to_example` and `sft_row` builds the same lines
  from today's `include=span` export, which is enough for one-turn examples.
