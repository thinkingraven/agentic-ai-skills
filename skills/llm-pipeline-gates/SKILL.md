---
name: llm-pipeline-gates
description: Design structured output contracts and gated prompt chains. One Pydantic model per stage used as both schema and validator, provider-enforced response formats, field descriptions, enums and explicit formats, retry with the validation error then fall back and log, format/content/logic gates between steps, business rules re-checked in code, halt vs retry vs re-prompt per stage, and selective context passing. Use when asked to "get JSON out of the LLM reliably", "chain these prompts", "add validation between steps", "the model returns malformed JSON", or "review my LLM pipeline".
---

# LLM Pipeline Gates

Turn a multi-step LLM task into a chain of focused calls where each stage emits a typed object and nothing flows on until a gate accepts it.
Gates rein in stochastic output; without them one bad early step poisons every later one.

## When to use

- Any LLM output consumed by code, an API or another agent.
- Splitting a complex prompt into stages (extract, assess, route, write).
- Malformed JSON, out-of-range values, invented categories or business-rule violations in production.
- Reviewing a pipeline for unchecked links, unbounded retries or lost context.
- If the next step depends on what is discovered at run time, use an agent loop instead (see `agent-tool-loop`); if steps are independent, run them in parallel.

## Procedure

1. Map the pipeline before writing prompts: list each stage, the typed object it produces, the gate that guards it, and its failure policy.
2. Define one Pydantic model per stage output and use it twice: its schema in the prompt and in the provider call, and the same model as the gate.
   - `Literal` or `Enum` for every categorical field, so "very" cannot appear where "high" belongs.
   - Explicit formats: `datetime` or ISO strings, units in field names, and today's date in the prompt when relative dates ("Friday") must resolve.
   - `Field(description=...)` on each field; the model reads it.
   - Nested models for lists of records, and constraints such as `min_length=1` or `ge=0`.
   - Required by default; optional only when absence is meaningful, so the model cannot silently omit data.
3. Get structure from the provider, best first: an enforced response format with the Pydantic model; tool or function-call arguments as a form to fill; prompt-only JSON as a last resort.
   Keep the Pydantic gate in every case; enforcement covers shape, not values or rules.
4. Write each stage prompt with the same pattern: role, task, business rules pasted verbatim as context, and "respond with JSON only, matching this schema".
5. Add the gates each stage's failure modes need.

   | Gate | Checks | Implementation |
   |---|---|---|
   | Format | Parses, required fields, types, enums, lengths | Pydantic `model_validate_json` |
   | Content | Required topics present, forbidden absent, quotes and facts exist in the sources, relevance | regex, substring against sources, embeddings, an LLM validator |
   | Logic | Numbers in range, consistency, business rules, generated code parses and passes tests | plain Python, `ast.parse`, test runner |

   Re-check every business rule in code even though the prompt states it: valid JSON can still say a "minor" claim costs $15,000.
6. Choose the failure policy per stage and cap it.
   - Halt with a logged reason for sensitive domains (finance, health, irreversible actions).
   - Plain retry only for transient faults; at temperature 0 it usually reproduces the same output.
   - Re-prompt with the validation error and the previous output for fixable errors.
   - Fallback after the cap: a predefined safe output, a simpler route or human review, plus a failure record instead of crashing the batch.
7. Pass validated objects between stages, serialized with `model_dump_json()`, never raw LLM text.
8. Manage context per stage.
   - Selective passing: forward only what the next stage needs (extract a product list rather than the whole plan).
   - Contextual reiteration: restate critical facts and constraints in later prompts.
   - Wrap handed-off data in labeled delimiters (`--- RESEARCH --- ... --- END RESEARCH ---`).
   - Each link is stateless: catch prompts that reference data the step never received ("the plan above") and pass the data itself.
9. Set temperature per stage: low for extraction, analysis and validation, higher only for creative stages.
   On current Claude models temperature is not settable, so lean on enforced schemas, enums and the gates themselves for consistency.
10. Log every stage: input, raw output, gate verdict, attempt number and reason.
11. Test each stage in isolation, test each gate with hand-built passing and failing outputs, and validate any LLM-based gate against labeled cases.

## Review checklist

- [ ] Every code-consumed output has a Pydantic model, and the same model validates it.
- [ ] Categorical fields use `Literal` or `Enum`, not free strings.
- [ ] Dates and numbers have explicit formats and units; relative dates have a reference date in the prompt.
- [ ] Optional fields are optional on purpose, and descriptions match defaults.
- [ ] The provider's enforced response format or tool arguments are used where available.
- [ ] Every link has a gate; the first link is gated most strictly.
- [ ] Business rules stated in prompts are also enforced in code.
- [ ] Generated code is stripped of fences, then checked with `ast.parse` and tests before use.
- [ ] Research or summary steps have a groundedness gate (quotes and facts exist in the sources).
- [ ] Retries are capped, include the validation error, and end in a defined fallback.
- [ ] A failed stage returns a failure record rather than crashing the whole batch.
- [ ] Stages receive validated objects, not raw text.
- [ ] No prompt refers to data the stage was not given.
- [ ] Each stage gets only the context it needs, with critical facts restated.
- [ ] Every stage logs input, output, verdict and attempt.
- [ ] Data is re-validated at every system boundary.

## Templates

```python
import json
import logging
import re
from typing import Callable, Literal, TypeVar

from openai import OpenAI  # any OpenAI-compatible client
from pydantic import BaseModel, Field, ValidationError

log = logging.getLogger("pipeline")
client = OpenAI()
MODEL = "your-model-id"
T = TypeVar("T", bound=BaseModel)


class Ticket(BaseModel):
    category: Literal["billing", "technical", "general"] = Field(description="Billing: charges, refunds")
    urgency: Literal["low", "medium", "high"]
    summary: str = Field(description="One sentence")
    customer_id: str = Field(description="Order or customer id, or 'N/A'")


class Resolution(BaseModel):
    action: Literal["reply", "refund", "escalate"]
    refund_usd: float = Field(ge=0, description="0 unless action is 'refund'")


MAX_AUTO_REFUND_USD = 100  # the same rule the prompt states


def resolution_gate(r: Resolution) -> None:
    """Logic gate: business rules re-checked in code."""
    if r.action != "refund" and r.refund_usd > 0:
        raise ValueError("refund_usd must be 0 unless action is 'refund'")
    if r.refund_usd > MAX_AUTO_REFUND_USD:
        raise ValueError(f"refund {r.refund_usd} exceeds {MAX_AUTO_REFUND_USD}; escalate instead")


def quotes_in_sources(text: str, sources: list[str]) -> list[str]:
    """Content gate: return quotations that appear in no source."""
    return [q for q in re.findall(r'"([^"]{8,})"', text) if not any(q in s for s in sources)]


def run_stage(name: str, system: str, payload: str, model_cls: type[T],
              check: Callable[[T], None] = lambda _: None, attempts: int = 3) -> T | None:
    """Call, validate shape and rules, re-prompt with the error, then fall back to None."""
    prompt = payload
    for attempt in range(1, attempts + 1):
        raw = client.chat.completions.create(
            model=MODEL, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": prompt}]).choices[0].message.content
        try:
            obj = model_cls.model_validate_json(raw)
            check(obj)
            log.info("%s attempt %d: pass", name, attempt)
            return obj
        except (ValidationError, ValueError) as err:
            log.warning("%s attempt %d failed: %s", name, attempt, err)
            prompt = (f"{payload}\n\nYour previous answer failed validation.\nError: {err}\n"
                      f"Previous answer:\n{raw}\nReturn corrected JSON only.")
    log.error("%s exhausted %d attempts; using fallback", name, attempts)
    return None


def stage_prompt(role: str, rules: str, model_cls: type[BaseModel]) -> str:
    return (f"You are {role}.\nApply these rules exactly:\n{rules}\n"
            f"Respond with JSON only, matching this schema:\n"
            f"{json.dumps(model_cls.model_json_schema())}")


def triage(email: str) -> dict:
    ticket = run_stage("extract", stage_prompt("a support triage agent", CATEGORY_RULES, Ticket),
                       email, Ticket)
    if ticket is None:
        return {"status": "needs_human", "stage": "extract"}
    resolution = run_stage("resolve", stage_prompt("a support resolution agent", REFUND_RULES,
                                                   Resolution),
                           ticket.model_dump_json(), Resolution, check=resolution_gate)
    if resolution is None:  # halt: money moves only on a validated decision
        return {"status": "needs_human", "stage": "resolve", "ticket": ticket.model_dump()}
    return {"status": "ok", "ticket": ticket.model_dump(), "resolution": resolution.model_dump()}
```

Enforced schema instead of `json_object`: `client.chat.completions.parse(model=MODEL, messages=..., response_format=Ticket).choices[0].message.parsed`.
Anthropic Messages API: pass `output_config={"format": {"type": "json_schema", "schema": Ticket.model_json_schema()}}` (or use the SDK's `messages.parse` helper), read the text block, and still validate with the Pydantic model; current Claude models reject non-default `temperature`.

LLM validator for nuanced content gates:

```text
System: You are a strict reviewer.
User: Check the text below against these criteria: {criteria}.
Reply PASS on the first line, or FAIL followed by a numbered list of specific problems.
--- TEXT ---
{text}
--- END TEXT ---
```

## Pitfalls

- Chaining without gates, so one hallucinated fact or broken format propagates through every later step.
- Schema-only gates that miss business-rule violations.
- Assuming Pydantic checks truth; it checks shape, and a valid object can hold invented values.
- Unbounded retry loops, or retries that resend the identical prompt.
- Running `ast.parse` or `json.loads` on output that still contains Markdown fences or prose.
- Unconstrained strings for categorical fields, and `default=None` fields the model quietly skips.
- Dumping full history into every prompt, which degrades quality and burns tokens.
- Treating "all gates passed" as "the answer is right"; gates only check what you thought to check.
- Trusting LLM-based gates without evaluating them; they are models too.
- No per-stage logs, so nobody can tell which link introduced the error.

## Output

- Build mode: a pipeline map (stage, output model, gates, failure policy, temperature), the Pydantic models, stage prompts, gate functions with passing and failing unit tests, and per-stage logging.
- Review mode: findings ranked by blast radius (ungated early link, missing rule check, unbounded retry, raw-text handoff, missing context), each as `file:line` - problem - concrete fix.

## References

- [Anthropic, Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
- [Pydantic documentation](https://docs.pydantic.dev/latest/)
- [OpenAI, Structured outputs](https://platform.openai.com/docs/guides/structured-outputs)
- [Anthropic, Structured outputs](https://docs.claude.com/en/docs/build-with-claude/structured-outputs)
