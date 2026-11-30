"""The Introspection training format (docs/TRAINING_FORMAT.md) and its provider views.

One line is one example: OpenAI chat `messages` with `trainable` on every message, optional
`tools` and `rejected`, and `metadata` that never reaches a provider.
"""

FORMAT = "introspection.training/v1"


def example(
    system: str,
    prompt: str,
    reply: str,
    metadata: dict,
    *,
    rejected: str | None = None,
    tools: list[dict] | None = None,
) -> dict:
    line = {
        "messages": [
            {"role": "system", "content": system, "trainable": False},
            {"role": "user", "content": prompt, "trainable": False},
            {"role": "assistant", "content": reply, "trainable": True},
        ],
        "tools": tools or [],
        "metadata": {"format": FORMAT, **metadata},
    }
    if rejected is not None:
        line["rejected"] = [{"role": "assistant", "content": rejected}]
    return line


def prompt_messages(line: dict) -> list[dict]:
    """Every message before the first trainable one."""
    first = next(index for index, message in enumerate(line["messages"]) if message.get("trainable"))
    return line["messages"][:first]


def sft(line: dict) -> dict:
    """The SFT row both providers read: messages and tools, metadata and rejected stripped."""
    row = {"messages": line["messages"]}
    if line.get("tools"):
        row["tools"] = line["tools"]
    return row


def dpo(line: dict) -> dict:
    """A preference pair in the Fireworks cookbook's shape; the Tinker adapter builds a LabeledComparison from the same parts."""
    prompt = [{key: value for key, value in message.items() if key != "trainable"} for message in prompt_messages(line)]
    chosen = [{key: value for key, value in message.items() if key != "trainable"} for message in line["messages"][len(prompt):]]
    return {"chosen": {"messages": prompt + chosen}, "rejected": {"messages": prompt + line["rejected"]}}
