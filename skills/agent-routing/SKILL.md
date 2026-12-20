---
name: agent-routing
description: Build or review a router or classify-then-act step that sends each input to one specialist agent, prompt, model or handler. Covers closed label sets, temperature 0, validating the label in code, a fallback branch, about 7 options per router with cascading beyond, route descriptions with exclusions, rule vs LLM vs embedding classifiers, content, round-robin and priority routing, hand-off transforms, and labelled test prompts. Use for "add a router", "classify the request then dispatch", "send easy queries to a cheap model", "why is it misrouting", "review this router".
---

# Agent Routing

Classify each input, then dispatch it to exactly one handler, with the label constrained, validated in code and logged.
The accuracy of everything downstream is capped by this step, so treat the router as a component with its own contract and test set.

## When to use

- Inputs fall into distinct categories that need different agents, prompts, tools or models (including cheap vs capable models).
- An acting agent with many tools picks the wrong ones, and a diagnosis step in front would narrow its choice.
- Work must be spread across identical workers, or urgent messages must jump the queue.
- Review mode: an intent classifier, `if label == ...` dispatch, embedding router, or a misrouting bug.
- Not routing: one input decomposed into several run-time tasks (use `agent-fanout-patterns`), or a fixed script where the orchestrator itself is the router (direct delegation).

## Procedure

1. Pick the strategy per routing axis.
   Content-based routes on intent, keywords, data type, source or tags.
   Round-robin or least-loaded spreads work over identical workers and is blind to content and urgency, while priority-based routing processes urgent messages first.
   Combine axes (service type plus urgency) with separate single-purpose classifiers and merge the signals in code.
2. Define a closed label set where each label maps to exactly one handler, plus an explicit fallback label such as `unknown`.
   Keep it to about 6 or 7 options per router, 10 at most; beyond that, cascade (a top router picks a group, a sub-router picks within it).
3. Write each route description as a routing contract: scope, one or two example inputs, and explicit exclusions ("Does not define features or tasks").
   Overlapping descriptions turn routing into a coin flip.
   Generate the catalog in the prompt from the handler registry so it cannot drift from the code.
4. Choose the cheapest classifier that meets the accuracy target.
   Rules (keywords, regex, metadata) are fast, free and testable but brittle to paraphrase and unlisted languages.
   Embedding similarity needs no parsing but always returns a "best" route, so add a minimum-similarity threshold and cache description embeddings at startup.
   An LLM handles nuance, context and many languages, at the cost of one call plus output validation.
5. For an LLM classifier, use temperature 0, list the labels, and demand exactly one label and nothing else.
   On current Claude models temperature is not settable, so get determinism from an enum output schema plus validation in code.
   Normalize (`strip().lower()`) and exact-match against the set; never substring-match, because `"eligible" in "ineligible"` is true.
   Prefer a forced tool call or structured output with an enum, and still validate in code.
   Send any label outside the set to the fallback, never to a guessed handler.
6. Dispatch through a dict from label to handler.
   The fallback answers generically, asks a clarifying question, or returns a readable "could not route" result.
7. When a route needs prerequisite data from other agents (pricing needs product and customer data), fetch it inside that route (concurrently if independent), accept caller-supplied context to skip those calls, and make the final handler tolerate missing inputs.
8. Shape the payload at each hand-off: enhance (attach customer tier), filter (drop the shipping address before a stock check), reformat (free text to typed `{sku, qty}`).
   Carry routing decisions such as `is_urgent` as typed parameters all the way to the tool that acts, and keep business rules (VIP priority, capacity) in code.
9. For diagnose-then-act, run the classifier first in code, then give the acting agent the label plus per-category guidance, with an "ask for missing details" exit in every category.
   Clear the acting agent's memory before each request.
10. Build a labelled test set covering every label, paraphrases, near-misses that probe descriptions ("history of Rome, Texas" vs "Rome, Italy"), other languages if relevant, and off-topic inputs that must hit the fallback.
    Report per-label accuracy and the top confusion pairs, and rerun it whenever a label, description or model changes.
11. Log every decision: request id, raw classifier output, label, score (for embeddings), handler, and whether the fallback fired.

## Review checklist

- [ ] The label set is closed, defined once, and each label maps to exactly one handler.
- [ ] An explicit fallback branch exists and a test exercises it.
- [ ] LLM classification runs at temperature 0 with "exactly one label, nothing else" instructions.
- [ ] The label is normalized and exact-matched in code (no substring checks), and unknown labels go to the fallback.
- [ ] Each router chooses among 7 or fewer options (10 hard maximum), or it cascades.
- [ ] Route descriptions state scope and exclusions, and no two overlap.
- [ ] The prompt catalog is generated from the handler registry, not hand-maintained.
- [ ] Embedding routers have a calibrated similarity threshold and cache description embeddings.
- [ ] Classifier type fits the input (rules for closed vocabularies, LLM or embeddings for free text).
- [ ] Urgency flags reach the acting tool as typed parameters, and round-robin is used only across identical workers.
- [ ] Payloads are filtered, enhanced or reformatted at hand-offs rather than passed along whole.
- [ ] Independent prerequisite calls inside a route run concurrently and tolerate missing data.
- [ ] Business rules live in code or tools, not in the classifier prompt, and agent memory is cleared between requests.
- [ ] A labelled test set with near-miss and off-topic prompts reports per-label accuracy.
- [ ] Every routing decision is logged with its raw output, label and score.

## Templates

Classification prompt:

```text
You classify incoming {domain} requests.
Labels:
- "{label_a}": {scope}. Not: {exclusions}.
- "{label_b}": {scope}. Not: {exclusions}.
- "unknown": fits none of the above.
Respond with exactly one label from {labels_json} and nothing else.
```

LLM router with validation, fallback and logging (`call_llm(system, user, temperature)` is a thin wrapper over your chat API using a `MODEL` constant):

```python
import json
import logging
from dataclasses import dataclass
from typing import Callable

log = logging.getLogger("router")
FALLBACK = "unknown"


@dataclass
class Route:
    label: str                       # lowercase, unique
    description: str                 # scope, examples, exclusions: the routing contract
    handler: Callable[[str], str]


def classify(text: str, routes: list[Route]) -> str:
    labels = [r.label for r in routes] + [FALLBACK]
    catalog = "\n".join(f'- "{r.label}": {r.description}' for r in routes)
    system = (f"You classify requests.\nLabels:\n{catalog}\n- \"{FALLBACK}\": fits none of the above.\n"
              f"Respond with exactly one label from {json.dumps(labels)} and nothing else.")
    raw = call_llm(system, text, temperature=0.0)
    label = raw.strip().strip('"').lower()
    if label not in labels:                          # exact match only
        log.warning("invalid label %r, using fallback", raw)
        label = FALLBACK
    log.info("route label=%s raw=%r", label, raw)
    return label


def route(text: str, routes: list[Route], fallback: Callable[[str], str]) -> str:
    handlers = {r.label: r.handler for r in routes}
    return handlers.get(classify(text, routes), fallback)(text)
```

Forced tool call with an enum (OpenAI-style shape):

```python
ROUTE_TOOL = {"type": "function", "function": {
    "name": "choose_route", "description": "Pick the single best route for the request.",
    "parameters": {"type": "object", "required": ["label"],
                   "properties": {"label": {"type": "string", "enum": LABELS}}}}}
resp = client.chat.completions.create(
    model=MODEL, temperature=0, messages=messages, tools=[ROUTE_TOOL],
    tool_choice={"type": "function", "function": {"name": "choose_route"}})
label = json.loads(resp.choices[0].message.tool_calls[0].function.arguments)["label"]
```

Anthropic Messages API: forced `tool_choice` (`any` or `tool`) returns a 400 on current Claude models, so pass `output_config={"format": {"type": "json_schema", "schema": ...}}` with the label as an enum (or use `client.messages.parse`), or `tool_choice={"type": "auto"}` with `"strict": true` on the tool and an explicit instruction to call it; pass no temperature, and still validate the label in code.

Embedding router with threshold and cached description vectors:

```python
import numpy as np


class EmbeddingRouter:
    def __init__(self, routes: list[Route], embed: Callable[[str], np.ndarray], threshold: float):
        self.routes, self.embed, self.threshold = routes, embed, threshold   # calibrate threshold on the test set
        self.vectors = [self._unit(embed(r.description)) for r in routes]   # computed once

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        return v / np.linalg.norm(v)

    def pick(self, text: str) -> tuple[str, float]:
        scores = [float(self._unit(self.embed(text)) @ v) for v in self.vectors]
        best = int(np.argmax(scores))
        if scores[best] < self.threshold:                # nothing fits: do not force a match
            return FALLBACK, scores[best]
        return self.routes[best].label, scores[best]
```

Priority queue, round-robin pool, and a hand-off transform:

```python
import heapq
import itertools

pool = itertools.cycle(identical_workers)                     # throughput only, blind to content
queue, seq = [], itertools.count()


def enqueue(msg: dict, urgent: bool) -> None:
    heapq.heappush(queue, (0 if urgent else 1, next(seq), msg))   # seq keeps FIFO within a level


def to_quote_input(order: dict, customer: dict) -> dict:
    return {"items": [{"sku": i["product_id"], "qty": int(i["quantity"])} for i in order["items"]],
            "customer_tier": customer["tier"]}               # shipping address and notes filtered out
```

Labelled test harness:

```python
from collections import Counter

CASES = [("Tell me about the history of Rome, Texas", "us_history"),
         ("Tell me about the history of Rome, Italy", "europe_history"),
         ("What's the weather on Mars?", FALLBACK)]


def router_accuracy(cases: list[tuple[str, str]], routes: list[Route]) -> float:
    confusions = Counter()
    for text, expected in cases:
        got = classify(text, routes)
        if got != expected:
            confusions[(expected, got)] += 1
    print("top confusions:", confusions.most_common(5))
    return 1 - sum(confusions.values()) / len(cases)
```

## Pitfalls

- Chatty classifier output ("The best agent is the Code Agent.") that fails an exact match, or is "fixed" by a loose substring check that mis-hits when one name contains another.
- No unknown branch, so off-topic inputs land on a specialist that answers confidently and wrongly.
- Too many options in one router, or overlapping descriptions; accuracy drops as the list grows.
- A hand-written catalog in the system prompt that drifts from the registered handlers.
- Embedding routers that always pick something, or that re-embed every description on every call.
- Urgency detected but never passed to, or acted on by, the handler.
- Keyword rules that miss paraphrases and other languages, or an LLM classifier used where a closed vocabulary makes rules cheaper and testable.
- Reusing an agent across requests without clearing memory, leaking one user's context into the next.
- Changing a label, description or model without rerunning the labelled test set.
- Relying on temperature 0 for determinism on models that do not accept it, instead of a closed output schema plus validation.

## Output

Build mode: the router code, a table of labels (label, handler, description with exclusions), the labelled test set, and the measured per-label accuracy with top confusions.
Review mode: findings ranked by severity (misroute or crash risk first, then accuracy, then cost and observability), each with file:line, the problem, and the concrete fix.

## References

- [Anthropic, Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
- [Ong et al., RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665)
