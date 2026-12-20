---
name: evaluator-optimizer-loop
description: Build or review generate-evaluate-revise loops, from LLM critique loops to test-driven repair of generated code. Covers numbered checkable criteria, an approval sentinel or structured verdict, feedback plus the previous draft, temperature by role, an iteration cap ending in an explicit failure status, diminishing-returns stops, objective evaluators (tests, schemas) over LLM critique, keeping the best attempt, sandboxing generated code, and logging every round. Use for "add a self-correction loop", "fix it until the tests pass", "add a critic", "review this reflection loop".
---

# Evaluator-Optimizer Loop

Wrap a generation step in a bounded loop: generate, evaluate against explicit criteria, feed specific feedback back with the previous draft, and revise until approved or capped.
A loop is only as good as its evaluator, so build and trust the evaluator before the loop.

## When to use

- An output must meet explicit, checkable criteria (a format, a compliance rule, a test suite, a schema, a word limit), first-pass quality falls short, errors are fixable from a description of them, and a few extra calls are acceptable.
- Review mode: an existing critic, reflection, self-correction or "retry until valid" loop.
- Skip it when no trustworthy evaluator exists (a weak judge converges on the wrong thing), or when a single pass or fail gate between stages is enough.

## Procedure

1. Write the criteria as a numbered checklist where each item is specific and checkable ("under 120 words", "no forward-looking statements").
   Give the criteria (or the original request) to the evaluator explicitly; criteria that live only in the generator's prompt are invisible to the judge.
2. Build the evaluator first, preferring the most objective source available: tests or execution, then schema or programmatic validation, then deterministic rules, then an LLM judge on a different model, then same-model self-critique.
   Run cheap code checks first and call the LLM judge only for what code cannot check; when only a person can judge, a blocking ask-the-user tool supplies the feedback.
3. Make the verdict machine-readable: a JSON field (`approved` plus per-criterion failures) or a sentinel the response must start with ("APPROVED").
   Parse with an exact match or `startswith`, never `"approved" in text` (it matches "not approved"), and count an unparseable verdict as not approved.
4. Require actionable feedback per failed criterion: what is wrong, quoted from the draft, and exactly what to change.
   For code, include the failing input, expected output, actual output, and the traceback.
5. Revise with the original task, the previous draft, and the feedback, so the generator edits rather than restarts, and choose deliberately between a fresh prompt (restated task, bounded size) and full history (more context, growing prompt).
6. Set temperature by role where the provider supports it: evaluator about 0 (0.1 at most), creative first draft up to 1.0, focused drafts around 0.5, revisions around 0.3.
   On current Claude models temperature is not settable, so get judge consistency from a closed verdict schema, validation in code, and repeated judge runs where stakes are high.
   A persona switch also works as a role signal: bold drafter first, strict reviser that "must correct previous issues" afterwards.
7. Stop on the first of: all criteria pass; the iteration cap (typically 5 to 10, set from measured convergence); diminishing returns (no score improvement for N rounds, or an unchanged draft).
8. Keep the best-scoring attempt, because outputs can regress between rounds.
   At the cap, return `status: "failed"` with the best draft, the last evaluation and the round count; never ship an unapproved draft as if it passed.
9. For test-driven repair, treat tests as the spec, keep the task text in sync with them, hold out some tests from the feedback to catch special-casing of visible inputs, and compare floats with a tolerance.
10. Never `exec` generated code in your own process: run it in a subprocess or container with a hard timeout, a throwaway directory, and no credentials in the environment.
11. Log every round as JSONL (round, prompt, output, feedback, score, verdict) and plot score per round to see convergence, oscillation or drift.
12. Optionally let the evaluator own the loop: it wraps the worker, holds `max_rounds`, and exposes `evaluate(prompt)` returning the final response, last evaluation and round count, so callers never call the worker directly.

## Review checklist

- [ ] Criteria are a numbered, checkable list, and the evaluator receives them explicitly.
- [ ] Objective checks (tests, schema, rules) run before, or instead of, an LLM judge.
- [ ] The verdict is structured or a sentinel, parsed by exact match or `startswith`, and parse failures are not approvals.
- [ ] Feedback is per criterion and actionable, and code feedback includes input, expected, actual and traceback.
- [ ] Each revision prompt includes the original task, the previous draft and the feedback.
- [ ] The evaluator runs at about temperature 0, or uses a closed schema and repeated runs where temperature is unavailable.
- [ ] A hard iteration cap, set from measured convergence, returns an explicit failure status when hit.
- [ ] A diminishing-returns stop exists, and the best attempt is kept, not just the last one.
- [ ] Judge and generator do not share blind spots on high-stakes checks (different model, or code checks).
- [ ] Generated code runs sandboxed, with a timeout and no secrets in scope, and held-out tests guard against overfitting.
- [ ] Every round is logged with prompt, output, feedback, score and verdict.

## Templates

`call_llm(system, user, temperature)` is a thin wrapper over your chat API using a `MODEL` constant; drop the temperature argument for models that reject it.

Evaluator prompt (structured verdict):

```text
You are a strict reviewer. Judge the draft ONLY against these numbered criteria:
{numbered_criteria}
Original request:
{request}
<draft>
{draft}
</draft>
Check each criterion individually. Return JSON only:
{"approved": true or false, "failures": [{"criterion": <number>, "problem": "<what is wrong, quoting the draft>", "fix": "<exactly what to change>"}]}
"approved" is true only when "failures" is empty.
```

Revision prompt:

```text
You wrote a draft for this request:
{request}
Your previous draft:
<draft>
{draft}
</draft>
A reviewer found these problems. Fix every one and keep everything else unchanged:
{feedback}
Return the complete revised draft only.
```

Control loop with code checks first, best-attempt tracking and an explicit status:

```python
import json
import time
from dataclasses import dataclass
from typing import Callable

MAX_ROUNDS = 5        # set from measured convergence; typically 5 to 10
PATIENCE = 2          # stop after this many rounds without a better score


@dataclass
class Verdict:
    approved: bool
    failures: list[dict]


def parse_verdict(raw: str) -> Verdict:
    try:
        data = json.loads(raw)
        failures = list(data.get("failures") or [])
        return Verdict(approved=data.get("approved") is True and not failures, failures=failures)
    except (json.JSONDecodeError, AttributeError, TypeError):
        return Verdict(False, [{"criterion": 0, "problem": "evaluator output unparseable", "fix": "re-evaluate"}])


def check(request: str, draft: str, code_checks: Callable[[str], list[dict]]) -> Verdict:
    failures = code_checks(draft)                     # schema, length, banned phrases: cheap and objective
    if failures:
        return Verdict(False, failures)
    raw = call_llm(EVALUATOR_SYSTEM, EVAL_PROMPT.format(request=request, draft=draft), temperature=0.0)
    return parse_verdict(raw)


def log_round(path: str, **record) -> None:
    record["ts"] = time.time()
    with open(path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def run_loop(request: str, code_checks: Callable[[str], list[dict]], trace: str = "loop.jsonl") -> dict:
    draft = call_llm(DRAFTER_SYSTEM, request, temperature=0.8)               # exploratory first draft
    best, best_v, stale = draft, None, 0
    for rnd in range(1, MAX_ROUNDS + 1):
        v = check(request, draft, code_checks)
        log_round(trace, round=rnd, draft=draft, approved=v.approved, failures=v.failures)
        if v.approved:
            return {"status": "approved", "output": draft, "rounds": rnd, "evaluation": []}
        if best_v is None or len(v.failures) < len(best_v.failures):
            best, best_v, stale = draft, v, 0
        else:
            stale += 1
        if stale >= PATIENCE or rnd == MAX_ROUNDS:                           # diminishing returns or cap
            break
        feedback = "\n".join(f"- [{f.get('criterion')}] {f.get('problem')} -> {f.get('fix')}" for f in v.failures)
        draft = call_llm(REVISER_SYSTEM, REVISE_PROMPT.format(request=request, draft=draft, feedback=feedback),
                         temperature=0.3)                                    # precise revision
    return {"status": "failed", "output": best, "rounds": rnd, "evaluation": best_v.failures}
```

Test-driven repair with a subprocess sandbox and held-out tests:

```python
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def run_tests(code: str, tests: Path, timeout: int = 30) -> tuple[int, str]:
    """Returns (failure count, report). Isolates the parent process only; use a container for hostile code."""
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "solution.py").write_text(code)
        Path(tmp, "test_solution.py").write_text(tests.read_text())
        try:
            proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short", "test_solution.py"],
                                  cwd=tmp, capture_output=True, text=True, timeout=timeout,
                                  env={"PATH": "/usr/bin:/bin"})              # no API keys in scope
        except subprocess.TimeoutExpired:
            return 1, f"Timed out after {timeout}s: infinite loop or blocking call?"
        report = (proc.stdout + proc.stderr)[-4000:]
        failed = sum(int(n) for n in re.findall(r"(\d+) (?:failed|errors?)\b", report))
        return (failed or (1 if proc.returncode else 0)), report


def repair(task: str, visible: Path, held_out: Path, max_rounds: int = 4) -> dict:
    code = extract_code(call_llm(CODER_SYSTEM, task, temperature=0.2))
    best_code, best_failed = code, None
    for rnd in range(1, max_rounds + 1):
        failed, report = run_tests(code, visible)
        if best_failed is None or failed < best_failed:
            best_code, best_failed = code, failed
        if failed == 0:
            held_failed, _ = run_tests(code, held_out)                      # catches special-cased inputs
            return {"status": "approved" if held_failed == 0 else "overfit", "code": code, "rounds": rnd}
        if rnd == max_rounds:
            break
        code = extract_code(call_llm(CODER_SYSTEM, FIX_PROMPT.format(task=task, code=code, report=report),
                                     temperature=0.2))
    return {"status": "failed", "code": best_code, "rounds": rnd, "failed_tests": best_failed}
```

`FIX_PROMPT` restates the task, shows the current code and the test report, and asks for the complete corrected module without special-casing test inputs.

## Pitfalls

- No iteration cap, or silently shipping the last unapproved draft when the cap is hit.
- Vague criteria or feedback ("improve it"), so the generator chases a moving target.
- Revisions without the previous draft, so each round restarts and may regress.
- Assuming each round is better instead of keeping the best one.
- Generator and judge on the same model sharing the same blind spots on high-stakes checks.
- Endless polishing with no diminishing-returns check, or two agents drifting into a conversation off the task.
- Requirements that live only in tests, or a model special-casing visible test inputs.
- `exec` of generated code in the host process, or float equality in tests.
- No per-round trace, so a misbehaving loop cannot be attributed to the prompt, the output or the feedback.

## Output

Build mode: the numbered criteria, the evaluator (code checks plus judge prompt), the loop code with cap, patience and status, the trace format, and a short note on the measured rounds-to-approval used to set the cap.
Review mode: findings ranked by severity (unsafe execution and silent unapproved output first, then non-termination and parsing bugs, then feedback quality and observability), each with file:line, the problem, and the concrete fix.

## References

- [Anthropic, Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
- [Madaan et al., Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651)
- [Shinn et al., Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)
