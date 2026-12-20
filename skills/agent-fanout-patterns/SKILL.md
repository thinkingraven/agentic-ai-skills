---
name: agent-fanout-patterns
description: Build or review fan-out in an LLM system - parallelization (scatter-gather over fixed sub-tasks) and orchestrator-workers (a planner picks sub-tasks per input, workers run them, a synthesizer integrates). Covers the dependency check, pairing decomposition with aggregation (concatenate, select, vote, synthesize), bounded concurrency, per-worker error capture, structured plans with a closed task-type vocabulary, plan validation, a generic fallback worker, and real synthesis. Use for "run these agents in parallel", "fan out and merge", "planner plus workers", "review this orchestrator".
---

# Agent Fan-out Patterns

Split work across concurrent LLM workers and merge the results without hidden dependencies, lost failures, or stapled-together output.
Covers both static fan-out (parallelization) and dynamic fan-out (orchestrator-workers).

## When to use

- Several independent analyses of the same input (legal, compliance, financial), or one large divisible input (chapters, files, records).
- A high-stakes label where one LLM answer is unreliable and a vote would help.
- Requests whose sub-tasks cannot be listed until the input is seen (a report with a variable number of panels, a varied research question).
- Review mode: thread pools or `asyncio.gather` over agents, planner prompts, worker registries, synthesis steps.
- Not fan-out: one input to one path (use `agent-routing`), or steps where each needs the previous output (chain them).

## Procedure

1. Classify the shape: sub-tasks listable at design time means parallelization; only knowable after seeing the input means orchestrator-workers.
2. Run the dependency check: list the sub-tasks and draw an edge wherever one needs another's output.
   Parallelize only nodes with no edges between them, chain the rest, and for mixed graphs fan out each independent layer in turn.
3. Choose decomposition and aggregation together:

   | Decomposition | Natural aggregation |
   |---|---|
   | Sectioning (split one large input) | Concatenate in order, or synthesize |
   | Aspects (several lenses on the same input) | Synthesizer LLM |
   | Identical tasks for diversity | Compare against criteria and select the best |
   | Identical tasks for reliability | Majority vote |

4. Use real concurrency (threads or asyncio, since LLM calls are I/O-bound); sequential calls in a loop labelled "parallel" are still sequential.
   Bound concurrency to the provider's rate limits, retry transient errors with backoff inside each worker, and set request timeouts on the client.
   Use one agent instance per concurrent branch, because agent memory is not built for concurrent runs.
5. Have workers return values, keyed by worker name rather than position or completion order.
   Avoid module-level result dicts, which keep stale results from earlier runs and hide failed workers.
6. Capture errors per worker and continue, then wait for every worker before aggregating.
   The aggregator names missing perspectives instead of crashing on a missing key or pretending the analysis is complete.
7. For voting, decorrelate voters (vary prompts, models or temperature), drop answers outside the label set, and require a strict majority, otherwise escalate.
8. Make synthesis an explicit LLM step with its own prompt: label and delimit each worker output, mark missing ones, require output sections, and instruct it to merge, resolve conflicts and flag gaps rather than append.
   Budget its context by truncating or summarizing the source and worker outputs.
9. For orchestrator-workers, ask the planner for a structured plan (JSON via structured output or a forced tool call, or XML tags) using a closed vocabulary of task types that matches the worker registry plus `general`.
   Ask for the minimal set of sub-tasks with a stated maximum, at low temperature.
   On current Claude models temperature is not settable, so rely on the closed schema and plan validation for consistency.
10. Validate the plan before running anything: it parses, is non-empty, stays under the task cap, and every task has a description.
    Map unknown types to the generic worker and log it; frequent generic use shows which specialist to build next.
    On an invalid plan, retry once with the validation error, then fail loudly.
11. Give each worker the original input plus its task description, since a description alone is not enough to do the work.
    Run independent plan tasks through the same bounded fan-out helper, so one failed task does not sink the run.
12. Synthesize against the original request and return the analysis, the plan, per-worker results including errors, and the report.
13. Wrap workers, the synthesis, or both in an evaluator-optimizer loop when quality must meet explicit criteria (see `evaluator-optimizer-loop`).
14. Log the plan, each worker's input, output, error and latency, and the aggregation result.

## Review checklist

- [ ] No parallel branch consumes another branch's output.
- [ ] Concurrency is real (pool or event loop), not a sequential loop.
- [ ] Concurrency is bounded, and workers retry transient errors with backoff.
- [ ] Every worker's exception is caught and recorded without killing the others.
- [ ] Aggregation waits for all workers (`join`, `result()`, `gather`) before it runs.
- [ ] Results are keyed by worker name, and there is no shared global results dict.
- [ ] Concurrent branches use separate agent instances.
- [ ] The aggregation method matches the decomposition strategy.
- [ ] Voters are decorrelated, and a no-majority outcome is handled.
- [ ] The synthesizer marks missing inputs, integrates rather than concatenates, and fits its context budget.
- [ ] The planner returns structured output with a closed task-type vocabulary.
- [ ] The plan is validated (parses, non-empty, capped, described) before execution.
- [ ] An empty or malformed plan triggers one repair attempt and then a loud failure.
- [ ] Unknown task types go to a generic worker and are logged.
- [ ] Workers receive the original input plus their task description.
- [ ] The planner is asked for the minimal set of tasks, with a maximum.
- [ ] The plan, worker results, errors and latencies are logged.

## Templates

`call_llm(system, user, temperature)` is a thin wrapper over your chat API using a `MODEL` constant.

Bounded fan-out with per-worker error capture:

```python
import json
import logging
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

log = logging.getLogger("fanout")
MAX_CONCURRENCY = 4                       # set from provider rate limits


def fan_out(tasks: dict[str, Callable[[], str]], max_workers: int = MAX_CONCURRENCY) -> dict[str, dict]:
    """Runs independent tasks concurrently and returns a result record for every task, failed or not."""
    def run(name: str, fn: Callable[[], str]) -> dict:
        start = time.monotonic()
        try:
            return {"ok": True, "result": fn(), "secs": time.monotonic() - start}
        except Exception as exc:          # one failed worker must not sink the rest
            log.exception("worker %s failed", name)
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "secs": time.monotonic() - start}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {name: pool.submit(run, name, fn) for name, fn in tasks.items()}
        return {name: f.result() for name, f in futures.items()}      # waits for every worker


def synthesize(request: str, results: dict[str, dict], max_chars: int = 4000) -> str:
    blocks = [f"<{name}>\n{r['result'][:max_chars] if r['ok'] else 'MISSING: ' + r['error']}\n</{name}>"
              for name, r in results.items()]
    user = (f"Original request:\n{request}\n\nSpecialist findings:\n" + "\n".join(blocks) +
            "\n\nWrite one integrated answer with sections: Summary, Key findings, Conflicts and resolution, "
            "Gaps (name every MISSING specialist), Recommendation. Merge the findings; do not list them in turn.")
    return call_llm("You synthesize specialist findings into one coherent answer.", user, temperature=0.3)


def vote(question: str, voters: list[Callable[[str], str]], labels: set[str]) -> str | None:
    """Voters differ by prompt or model so their errors are not correlated; None means escalate."""
    results = fan_out({f"v{i}": (lambda v=v: v(question)) for i, v in enumerate(voters)})
    answers = [r["result"].strip().lower() for r in results.values() if r["ok"]]
    answers = [a for a in answers if a in labels]
    if not answers:
        return None
    label, count = Counter(answers).most_common(1)[0]
    return label if count > len(voters) // 2 else None
```

Orchestrator-workers with a validated plan and a generic fallback:

```python
PLANNER_PROMPT = """You plan work for a team of specialists.
Allowed task types: {types} (use "general" only if none fits).
Use the smallest set of self-contained tasks that fully answers the request, at most {max_tasks}.
Return JSON only: {{"analysis": "<one paragraph>", "tasks": [{{"type": "<allowed type>", "description": "<what to do>"}}]}}
Request and data:
{request}"""

WORKERS: dict[str, Callable[[str, str], str]] = {
    "hematology": hematology_worker,      # each worker: (original_input, task_description) -> str
    "renal_function": renal_worker,
    "general": generic_worker,            # always present
}
MAX_TASKS = 6


class PlanError(ValueError):
    pass


def validate_plan(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        plan = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PlanError(f"not valid JSON: {exc}") from exc
    tasks = plan.get("tasks") or []
    if not tasks or len(tasks) > MAX_TASKS:
        raise PlanError(f"plan must have 1 to {MAX_TASKS} tasks, got {len(tasks)}")
    for t in tasks:
        if not str(t.get("description", "")).strip():
            raise PlanError(f"task without description: {t}")
        if t.get("type") not in WORKERS:
            log.warning("unmapped task type %r, using general", t.get("type"))
            t["type"] = "general"
    return plan


def make_plan(request: str) -> dict:
    prompt = PLANNER_PROMPT.format(types=json.dumps(sorted(WORKERS)), max_tasks=MAX_TASKS, request=request)
    raw = call_llm("You are a planner. Output JSON only.", prompt, temperature=0.0)
    try:
        return validate_plan(raw)
    except PlanError as err:              # one repair attempt, then fail loudly
        retry = f"{prompt}\n\nYour previous plan was invalid ({err}). Return a corrected plan."
        return validate_plan(call_llm("You are a planner. Output JSON only.", retry, temperature=0.0))


def orchestrate(request: str) -> dict:
    plan = make_plan(request)
    tasks = {f"{i}:{t['type']}": (lambda t=t: WORKERS[t["type"]](request, t["description"]))
             for i, t in enumerate(plan["tasks"])}
    results = fan_out(tasks)
    return {"analysis": plan.get("analysis", ""), "plan": plan["tasks"],
            "worker_results": results, "report": synthesize(request, results)}
```

For a stricter plan, use structured output whose JSON schema holds the task list with `type` as an enum.
In the Anthropic Messages API, forced `tool_choice` returns a 400 on current Claude models, so pass `output_config={"format": {"type": "json_schema", "schema": ...}}` (or use `client.messages.parse`) with no temperature, and keep `validate_plan` as the final check.

## Pitfalls

- Parallelizing dependent work, so a downstream branch runs on nothing.
- Aggregating before every worker finishes, or a thread exception that silently leaves a key missing.
- Assuming output order matches submission order.
- Unbounded fan-out that trips rate limits and turns into a retry storm.
- Correlated voters (same model, same prompt, low temperature) that agree on the same mistake.
- A synthesizer that overflows its context, or just concatenates worker outputs.
- Malformed plans that parse to an empty list so nothing runs, with no error raised.
- Free-text task types with no closed vocabulary, and no generic worker, so one unexpected type crashes the run.
- Over-decomposition: every extra task is another LLM call and another output for the synthesizer.
- Workers given only a task description and not the original data.

## Output

Build mode: the dependency graph (Mermaid), the chosen decomposition and aggregation pair with the reason, the fan-out or orchestrator code, and tests for a failing worker, a malformed plan, an unmapped task type, and a no-majority vote.
Review mode: findings ranked by severity (wrong or lost results first, then reliability under failure and load, then cost and observability), each with file:line, the problem, and the concrete fix.

## References

- [Anthropic, Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
- [Anthropic, How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
- [Wang et al., Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171)
