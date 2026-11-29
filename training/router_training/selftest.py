"""Check label.py's decisions and build_dataset.py without the platform.

Turns a {"messages": [...]} file into fake export spans (in the GenAI span shape the CLI exports),
corrupts some replies, labels them the way label.py would, builds the dataset and checks that every
example comes back with its original answer.

  uv run python -m router_training.selftest --data train.jsonl
"""

import argparse
import json
import random
from pathlib import Path

from .build_dataset import build, held_out_prompts
from .label import decide
from .config import ROOT, field_labels, load_config, parse_reply, system_prompt, target_from_labels


def span(index: int, prompt: str, reply: str, labels: list[str]) -> dict:
    return {
        "trace_id": f"{index:032x}",
        "span_id": f"{index:016x}",
        "start_time": f"2026-11-29T00:00:{index % 60:02d}Z",
        "attributes": {"gen_ai": {
            "operation": {"name": "chat"},
            "conversation": {"id": f"conv-{index}"},
            "input": {"messages": [{"role": "user", "parts": [{"type": "text", "content": prompt}]}]},
            "output": {"messages": [{"role": "assistant", "parts": [{"type": "text", "content": reply}]}]},
        }},
        "annotation": {"labels": labels},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "training/prompt-router.yaml")
    parser.add_argument("--spans-out", type=Path, help="Also write the fake export, for build_dataset.py --spans")
    args = parser.parse_args()
    config = load_config(args.config)
    rnd = random.Random(1)

    source = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    assert all(row["messages"][0]["content"] == system_prompt(config) for row in source), "system prompt drifted from agents/agent.yaml"

    spans, truth, verdicts = [], {}, {"correct": 0, "wrong": 0, "garbled": 0}
    for index, row in enumerate(source):
        prompt, answer = row["messages"][1]["content"], row["messages"][2]["content"]
        expected = parse_reply(answer, config)
        assert expected is not None, f"row {index}: answer is not a valid routing object"
        assert target_from_labels(set(field_labels(expected, config)), config) == expected, f"row {index}: labels do not round-trip"
        roll = rnd.random()
        if roll < 0.2:
            reply, kind = json.dumps({**expected, "complexity": expected["complexity"] % 5 + 1}), "wrong"
        elif roll < 0.25:
            reply, kind = "```json\n" + answer + "\n```", "garbled"
        else:
            reply, kind = answer, "correct"
        verdicts[kind] += 1
        labels, _ = decide({"expected": expected}, parse_reply(reply, config), config)
        assert labels[0] == config["verdicts"]["correct" if kind == "correct" else "wrong"], f"row {index}: verdict {labels[0]} for a {kind} reply"
        spans.append(span(index, prompt, reply, labels))
        truth[prompt] = answer
    spans.append(span(len(source), "Unlabelled prompt", '{"complexity": 1}', [config["verdicts"]["needs_review"]]))

    if args.spans_out:
        args.spans_out.write_text("".join(json.dumps(item) + "\n" for item in spans))
    rows, stats = build(spans, config)
    built = rows["train"] + rows["validation"]
    held_out = held_out_prompts(config) & set(truth)
    assert len(built) == len(source) - len(held_out), f"{len(built)} rows built from {len(source)}, {len(held_out)} held out"
    for row in built:
        assert row["messages"][2]["content"] == truth[row["messages"][1]["content"]], "a target differs from the original answer"
        assert row["messages"][0]["content"] == system_prompt(config)
    assert not held_out & {row["messages"][1]["content"] for row in built}, "a held-out prompt reached training"
    print(json.dumps({"replies": verdicts, **{key: value for key, value in stats.items() if not key.startswith("label:")}}, indent=2))
    print(f"ok: {len(built)} examples rebuilt with their original answers, {len(held_out)} held out for evals")


if __name__ == "__main__":
    main()
