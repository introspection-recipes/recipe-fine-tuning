import { expect } from "vitest";
import { createJudge, describeEval } from "vitest-evals";
import { createRecipeHarness, recipeCases } from "@introspection-ai/vitest-evals";

const FIELDS = ["complexity", "math", "code", "reasoning", "route"] as const;
type Field = (typeof FIELDS)[number];
type Routing = Record<Field, number | boolean | string>;

function parse(output: string): Routing | null {
  try {
    const value = JSON.parse(output.trim());
    const keys = Object.keys(value);
    return keys.length === FIELDS.length && FIELDS.every((field, index) => keys[index] === field)
      ? (value as Routing)
      : null;
  } catch {
    return null;
  }
}

const ValidObject = createJudge<unknown, string>("valid_object", ({ output }) => ({
  score: parse(output) ? 1 : 0,
  metadata: { rationale: parse(output) ? "one routing object" : `not one routing object: ${output.slice(0, 120)}` },
}));

const fieldJudge = (field: Field) =>
  createJudge<unknown, string, { expected: Routing }>(field, ({ output, expected }) => {
    const got = parse(output)?.[field];
    return {
      score: got === expected[field] ? 1 : 0,
      metadata: { rationale: `expected ${JSON.stringify(expected[field])}, got ${JSON.stringify(got)}` },
    };
  });

describeEval("Route held-out prompts", { harness: createRecipeHarness(), judgeThreshold: null }, (it) => {
  it.for(recipeCases("route-held-out"))("$name", async ({ input, expected }, { run }) => {
    const result = await run(input);
    await expect(result.output).toSatisfyJudge(ValidObject, { threshold: null });
    for (const field of FIELDS) {
      await expect(result.output).toSatisfyJudge(fieldJudge(field), { expected: expected as Routing, threshold: null });
    }
  });
});
