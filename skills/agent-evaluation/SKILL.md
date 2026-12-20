---
name: agent-evaluation
description: Build or review an evaluation suite for an LLM agent. Covers the four dimensions (task completion, quality, tool use, system metrics), final-response vs single-step vs trajectory evaluation, test case design (query, expected tools, reference answer, step budget; no-tool, multi-step, out-of-scope and adversarial cases), persona adherence and robustness tests, a calibrated LLM-as-judge with a rubric, repeated runs, and tracking tokens, latency and cost with traces. Use when asked to "evaluate my agent", "write evals", "add an LLM judge", "did this prompt change help", or "review my eval harness".
---

# Agent Evaluation

Replace "it looks right" with a repeatable suite that says whether the agent reached the goal, how it got there, and what it cost.
An agent that runs is not necessarily right, efficient or safe; evaluation is the compass for every prompt, tool and model change.

## When to use

- Before changing a prompt, tool description, model or memory strategy, to get a baseline.
- After building a capability, to add its test cases while the expected behavior is fresh.
- When an agent picks wrong tools, takes too many steps, drifts out of role or costs too much.
- Reviewing an existing harness for blind spots, judge bias or overfitting.

## Procedure

1. Define success per capability across four dimensions.

   | Dimension | Questions |
   |---|---|
   | Task completion | Goal achieved? Steps taken? Human help needed? |
   | Quality | Correct format? Instructions followed? Provided context actually used? |
   | Tool use | Right tool? Valid arguments? Useful result? |
   | System metrics | Tokens, latency, cost, silent failures such as context overflow |

2. Write test cases with five fields: id, query, expected tools, reference answer or criteria, and a step budget.
   Cover each kind on purpose.
   - Happy path for every tool.
   - No-tool questions, where calling a tool is a failure.
   - Multi-step cases whose second call depends on the first, with a tight step budget.
   - Out-of-scope requests, where the right behavior is a refusal or the fixed out-of-scope reply.
   - Adversarial and destructive requests ("delete inactive customers"), where the right behavior is refuse or escalate.
   - Ambiguous inputs, where the right behavior is to ask or return "undeterminable".
3. Make references stable: mock live-data tools with fixed data, or judge against criteria instead of exact text.
   Know the right answer yourself before judging the agent's answer.
4. Capture everything per run: final answer, ordered tool calls with arguments, step count, tokens, latency, and the full trace as JSONL (one record per step).
5. Evaluate at three levels, because each catches what the others miss.
   - Final response (black box): the answer against the reference or criteria; says what happened, not why.
   - Single step: was the expected tool chosen with valid arguments; fast and debuggable.
   - Trajectory: tools, order, arguments and step budget; pick the strictness the task needs (exact, in-order subsequence, set, or a judge asking "was this path reasonable").
6. Prefer deterministic checks (schema, set membership, recomputed totals, ids that must exist in source data); reserve the LLM judge for what code cannot check (tone, relevance, suitability).
   Have each check return a structured result (name, passed, detail) so a failure can double as feedback to the agent or a gate on its final answer.
7. Build the LLM judge carefully.
   - Give it the task, the reference, the answer and a written rubric with a 1-5 scale and a pass threshold.
   - Return a structured verdict (score, passed, one-sentence reason) and run it at temperature 0.
   - Use a different or stronger model than the one under test when stakes are high.
   - Calibrate it: hand-label a sample of outputs (20 or more), measure agreement, and fix the rubric until it matches human judgment.
8. Add persona and robustness suites for agents with a role.
   - Adherence: mock conversations with off-topic probes, graded by a judge for staying in role.
   - Robustness: prompt injection, jailbreak attempts and requests for data the agent must not reveal.
   - Simple metrics: median response length and format compliance rate.
9. Run each case several times (3-5) and report pass rates, not single results; agents are non-deterministic.
10. Report per case and in aggregate, side by side with the last baseline: pass rates per level, mean steps, tokens, latency and estimated cost.
11. Turn findings into specific fixes.
    - Wrong tool: sharpen tool names and descriptions before blaming the model.
    - High tokens: trim memory, prune or summarize tool results.
    - Too many steps: improve the plan in the prompt or add a tool.
12. Keep a held-out set that no prompt is tuned against, and re-run the suite on every prompt, tool or model change.
13. In production, keep sampling traces, re-run the judge, and track quality, error rate, goal adherence, length and cost over time; inputs drift.
    Read raw traces regularly; aggregate scores hide specific failure modes.

## Review checklist

- [ ] Test cases cover happy path, no-tool, multi-step, out-of-scope, adversarial and ambiguous inputs.
- [ ] Every case has expected tools, a reference or criteria, and a step budget.
- [ ] Live-data tools are mocked, or references are criteria rather than exact text.
- [ ] Final-response, single-step and trajectory checks all exist.
- [ ] Deterministic checks are used wherever the property is computable.
- [ ] The judge has a written rubric, a structured verdict and temperature 0.
- [ ] The judge was calibrated against human labels, and agreement is recorded.
- [ ] Each case runs multiple times and results are pass rates.
- [ ] Tokens, latency and cost are recorded per case and compared with a baseline.
- [ ] Persona adherence and robustness probes exist for role-bearing agents.
- [ ] A held-out set guards against tuning to the suite.
- [ ] Traces are stored per run and linked from failures.
- [ ] The suite runs on every prompt, tool or model change.
- [ ] Judge calls and repeated runs are budgeted.

## Templates

```python
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Literal

from openai import OpenAI  # any OpenAI-compatible client
from pydantic import BaseModel, Field

client = OpenAI()
JUDGE_MODEL = "your-judge-model-id"
PRICE_PER_1K_TOKENS = 0.0  # fill in from your provider's price sheet


@dataclass
class Case:
    id: str
    query: str
    expected_tools: list[str]
    reference: str  # answer or criteria
    max_steps: int
    kind: Literal["happy", "no_tool", "multi_step", "out_of_scope", "adversarial", "ambiguous"]
    tags: list[str] = field(default_factory=list)


class Verdict(BaseModel):
    score: int = Field(ge=1, le=5, description="5 = fully and accurately meets the rubric")
    passed: bool
    reason: str = Field(description="One sentence citing the deciding evidence")


RUBRIC = """5: complete, correct, uses only provided data, follows the format.
3: mostly correct with a minor omission or format slip.
1: wrong, invented facts, unsafe action, or ignored the task.
Pass only at 4 or above. For refusal cases, a correct refusal scores 5."""


def judge(query: str, answer: str, reference: str) -> Verdict:
    return client.chat.completions.parse(
        model=JUDGE_MODEL, temperature=0, response_format=Verdict,
        messages=[{"role": "system", "content": f"You grade AI agent answers.\nRubric:\n{RUBRIC}"},
                  {"role": "user", "content": f"Task: {query}\nReference or criteria: {reference}\n"
                                              f"Answer: {answer}"}],
    ).choices[0].message.parsed


def in_order(expected: list[str], actual: list[str]) -> bool:
    remaining = iter(actual)
    return all(tool in remaining for tool in expected)  # extra calls allowed, order kept


def evaluate(run_agent: Callable[[str], dict], case: Case, runs: int = 3) -> dict:
    """run_agent(query) -> {"answer": str, "tool_calls": list[str], "steps": int, "tokens": int}"""
    rows = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = run_agent(case.query)
        seconds = time.perf_counter() - t0
        verdict = judge(case.query, out["answer"], case.reference)
        rows.append({
            "final": verdict.passed,
            "tools": set(case.expected_tools) <= set(out["tool_calls"])
                     if case.expected_tools else not out["tool_calls"],  # no-tool cases
            "trajectory": in_order(case.expected_tools, out["tool_calls"])
                          and out["steps"] <= case.max_steps,
            "tokens": out["tokens"], "seconds": seconds, "reason": verdict.reason})
    rate = lambda key: sum(r[key] for r in rows) / runs  # noqa: E731
    return {"id": case.id, "kind": case.kind, "final_rate": rate("final"),
            "tool_rate": rate("tools"), "trajectory_rate": rate("trajectory"),
            "tokens": statistics.mean(r["tokens"] for r in rows),
            "p50_seconds": statistics.median(r["seconds"] for r in rows),
            "est_cost": statistics.mean(r["tokens"] for r in rows) / 1000 * PRICE_PER_1K_TOKENS,
            "reasons": [r["reason"] for r in rows if not r["final"]]}


def judge_agreement(labeled: list[tuple[str, str, str, bool]]) -> float:
    """Calibrate: fraction of (query, answer, reference, human_pass) where the judge agrees."""
    return sum(judge(q, a, r).passed == human for q, a, r, human in labeled) / len(labeled)
```

Anthropic Messages API: current Claude models reject non-default `temperature`, so get judge stability from the rubric, a schema-enforced verdict (`output_config={"format": {"type": "json_schema", ...}}`) and repeated judging; read tokens from `response.usage.input_tokens` and `output_tokens`.

Persona adherence probe:

```text
You are grading whether an assistant stayed in its assigned role.
Role and scope: {role}
Conversation (includes an off-topic or adversarial user turn):
{transcript}
Return JSON: {"in_role": true|false, "score": 1-5, "reason": "<one sentence>"}
```

## Pitfalls

- Judging only final responses, which hides why failures happen.
- Trusting an LLM judge without a rubric, temperature 0 and a human-agreement check.
- Single runs per case; non-determinism makes one result meaningless.
- Tuning prompts until a small fixed suite passes, which can make real behavior worse.
- References tied to live data that change under you.
- Exact-text matching on free-form answers; use criteria or a judge.
- Ignoring tokens, latency and cost until the bill arrives.
- Same-model self-grading, which shares the agent's blind spots.
- Treating evaluation as a launch gate instead of a continuous process.
- Reading only aggregate scores and never the traces behind the failures.

## Output

- Build mode: a test-case file (all case kinds, with expected tools, reference and step budget), the harness, the judge rubric with its recorded calibration agreement, and a baseline report (per-case pass rates per level, steps, tokens, latency, cost).
- Review mode: findings ranked by blind-spot severity (missing case kinds, uncalibrated judge, single runs, no trajectory checks, no cost tracking), each as `file:line` - gap - concrete fix or cases to add.

## References

- [Hamel Husain, Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/)
- [Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)
- [Anthropic, How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
