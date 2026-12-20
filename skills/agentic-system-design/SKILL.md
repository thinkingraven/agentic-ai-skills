---
name: agentic-system-design
description: Design an LLM agent or multi-agent system from a requirement, or review an existing design. Decides automation vs agentic, maps the process agent-centrically, picks and combines workflow patterns (chaining, routing, parallelization, evaluator-optimizer, orchestrator-workers), chooses single vs multi-agent and orchestrator vs peer-to-peer, writes a one-job spec per agent, assigns state ownership and a failure ladder, and outputs a design doc with a Mermaid diagram. Use for "design an agent for X", "should this be agentic", "multi-agent architecture for Y", "review this agent design".
---

# Agentic System Design

Turn a requirement into a buildable agent architecture, or audit an existing one, with every control-flow, state and failure decision made explicit.
The result is a design doc a team can implement and review, with the diagram kept as text next to the code.

## When to use

- A new requirement might need LLM agents: "build an agent that handles X", "automate this process with AI".
- Someone asks whether a task should be agentic at all, or which workflow pattern fits.
- One agent has grown too many tools or responsibilities, or an existing design or agent codebase needs a structural audit (review mode).
- For a single component, use `agent-routing`, `agent-fanout-patterns` or `evaluator-optimizer-loop` instead.

## Procedure

1. Pin down the requirement: goal, inputs, outputs, success measure, constraints (latency, cost, compliance) and every external side effect.
   Confirm the job has a defined start and end; a workflow finishes a task, while a chatbot runs until the user stops.
2. Map the current process as-is: activities, order and dependencies, inputs and outputs per task, decision points as if-then rules.
   Draw it in Mermaid with purpose-revealing labels ("Check Inventory", never "Get Data").
3. Apply the automation gate.
   If the process is well defined, efficient and stable, and you can say at design time where control goes on every branch, recommend plain automation (LLM calls inside fixed steps are fine) and stop.
   Go agentic only when inputs vary enough that the path must be chosen or generated per input.
4. Mine the as-is diagram for agent candidates: sequential steps, inflection points where the flow diverges, wait points ("order and wait", "escalate to HQ"), and independent checks that can move into a parallel block under one coordinator.
5. Write the agent-centric model: capabilities (what each agent may decide or do alone), goal structure and success measure, decision framework, adaptation rules, environment constraints, feedback loops.
6. Choose patterns with the decision guide below; answers are additive and most systems combine two or three.
7. Decide single vs multi-agent.
   Keep one agent with a handful of tools if it does the job reliably; every agent added is another hand-off to route, serialize and keep in sync.
   Split only when requests are varied, roles need different knowledge, tools or data access, or steps must be delegated, checked and recombined.
8. Choose the topology.
   Default to an orchestrator (hub and spoke) when steps and their order are known: one place for state, ordering and debugging.
   Use peer-to-peer only where the sequence emerges from what agents discover, and budget for tracking overall state; never a full mesh.
   Check every node that all requests pass through for bottleneck risk.
9. Write one spec per agent (template below): one job, a four-part system prompt (who, does, does not, tools), typed input and output, building block, model and temperature.
   Keep routing ("who does it") and action planning ("what needs doing") in separate components.
10. Design state and data flow: write the per-request state schema, mark each field ephemeral or persistent, name the single source of truth (outside the agents, touched only through tools), and list the slice each worker receives.
    Put a transform (enhance, filter, reformat) at each hand-off, and compute prices, totals and counts in tools, never in LLM text.
11. Split work between code and model: enforce mandatory ordering and business invariants in code or tools, and leave only judgment calls to the LLM.
    Make check-and-act atomic, for example one tool that re-checks stock and writes the sale.
12. Define the failure ladder for every step that can fail, give every loop an exit condition, and place guardrails (verification, sensitive-data filters) on the data path while drawing it.
    Keep non-critical work (feedback capture, analytics) off the hot path.
13. Plan evaluation and observability: labelled test inputs per decision point, logs of input, output and decision (label, verdict, plan) at every step, and modular steps a stronger model could later absorb.
14. Write the design doc (see Output); in review mode, run the Review checklist against the existing design or code instead of steps 6 to 13.

### Pattern decision guide

1. Is a fixed, deterministic process good enough? Plain automation, stop.
2. Are the sub-tasks unknown until you see the input? Orchestrator-workers (plan, delegate, synthesize).
3. Do inputs fall into distinct categories that need different handling? Put a router in front.
4. Do sub-tasks depend on each other's outputs? Chain them; if independent, parallelize them.
5. Must an output meet explicit, checkable criteria? Wrap that step in an evaluator-optimizer loop with a cap.
6. Is a single answer unreliable for a high-stakes label? Run identical tasks in parallel and vote.

Routing sends one input down one path, while orchestrator-workers decomposes it into several tasks.
Parallelization has sub-tasks fixed at design time, while orchestrator-workers generates them per input.

### Failure ladder

1. Transient error (timeout, rate limit): retry with exponential backoff and a bounded attempt count.
2. Still failing or not transient: fall back to an alternative agent, a simpler tool, or another branch.
3. No fallback and earlier steps changed external state: run compensating actions (refund the charge, release the hold).
4. Ambiguous, complex or critical: pause and escalate to a human with inputs, intermediate results and logs.
5. Otherwise: terminate cleanly and report the failure with context; never "just continue" on lost state.

## Review checklist

- [ ] The automation gate was answered; agents are not used where a fixed process is efficient and stable.
- [ ] The workflow has a defined start and an explicit end condition.
- [ ] The diagram exists as text, matches the implementation, labels say what each node does, and data on each edge is named.
- [ ] Each agent has one job, a system prompt that states what it does not do, and a reason to exist beyond relaying messages.
- [ ] Each agent has a tool for anything live, private or computed, instead of answering from training data.
- [ ] Routing (who) and planning (what) are separate components.
- [ ] Each router chooses among about 7 options or fewer, validates its label, and has a fallback branch.
- [ ] Parallel branches are truly independent and gather before any decision node.
- [ ] Every loop or "send back" edge has an exit condition and a cap that ends in an explicit failure status.
- [ ] There is no full mesh, peer-to-peer use is justified, and no node every request passes through is an unexamined bottleneck.
- [ ] A per-request state schema exists, with one source of truth outside the agents, and workers receive only their slice.
- [ ] Mandatory ordering and business invariants are enforced in code or tools, not only in prompts.
- [ ] Arithmetic, prices and totals are computed in tools, and check-and-act happens inside one tool call.
- [ ] Side-effecting steps have compensating actions or run last.
- [ ] Each failure-prone step has a retry, fallback, compensation, escalation and report path.
- [ ] Guardrails sit on the data path, and non-critical work is off the hot path.
- [ ] Agent memory is reset per request, and concurrent branches use separate agent instances.
- [ ] Model calls go through one helper with a central model setting.
- [ ] Every step logs its input, output and decision, and each decision point has labelled test inputs.

## Templates

Agent spec (one per agent):

```text
Agent: <Name>            Job: <the single thing it does, one sentence>
Building block: direct | persona-augmented | knowledge-augmented | RAG | evaluation | routing | action planning
System prompt:
  You are <role>.
  Your sole purpose is <job>.
  You do not <adjacent jobs owned by other agents>.
  You ONLY have access to <tools>.
Knowledge: <curated text, retrieval source, memory>
Tools: <name(args) -> return shape; side effects; error string it returns>
Input contract: <typed fields it receives, nothing else>
Output contract: <typed fields or closed labels the next step parses>
Model / temperature: MODEL, 0 for classify or judge, 0.3-0.5 for analysis, higher for creative drafts
  (current Claude models reject temperature: use closed output schemas and code validation instead)
Decides alone: <...>      Escalates when: <...>      Failure handling: <ladder rungs used>
```

Architecture diagram skeleton:

```mermaid
flowchart TD
    U([Request]) --> O[Orchestrator: parse, own state]
    O -->|items, needed_by| A[Inventory agent]
    O -->|items, tier| B[Quoting agent]
    A & B --> O
    A --> T1[[tool: check_stock]] --- DB[(Source of truth)]
    O --> D{Can fulfil?}
    D -->|yes| C[[tool: commit_sale, check-and-act]]
    D -->|no| R([Reject with reason])
    C -->|failed| F[Failure ladder]
```

Model helper and an orchestrator that enforces order in code:

```python
import os
import time
from dataclasses import dataclass

from openai import OpenAI

MODEL = os.environ.get("LLM_MODEL", "your-model-id")
client = OpenAI()


def call_llm(system: str, user: str, temperature: float = 0.0) -> str:
    """Single choke point for model calls: add retries, logging and cost tracking here."""
    resp = client.chat.completions.create(
        model=MODEL, temperature=temperature,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content  # Anthropic: messages.create(system=..., max_tokens=...), no temperature; read resp.content[0].text


@dataclass
class OrderState:
    """Per-request state owned by the orchestrator; persistent facts stay in the DB behind tools."""
    request_id: str
    items: list[dict]
    needed_by: str
    stock: dict | None = None
    quote: dict | None = None


def with_retry(step, attempts=3, base_delay=1.0, retry_on=(TimeoutError, ConnectionError)):
    for i in range(attempts):
        try:
            return step()
        except retry_on:
            if i == attempts - 1:
                raise
            time.sleep(base_delay * 2 ** i)


def handle_order(s: OrderState) -> dict:
    s.stock = with_retry(lambda: inventory_agent.run(items=s.items, needed_by=s.needed_by))
    if not s.stock["can_fulfil"]:
        return {"status": "rejected", "reason": s.stock["reason"]}
    s.quote = quoting_agent.run(items=s.items)              # slice: no shipping or payment data
    result = commit_sale(s.request_id, s.quote)              # tool re-checks stock and writes atomically
    if not result["success"]:
        escalate_to_human(s, reason=result["reason"])
        return {"status": "failed", "reason": result["reason"]}
    return {"status": "fulfilled", "quote": s.quote}
```

## Pitfalls

- Calling a fixed sequence of LLM calls "agentic", or using agents where automation would do and paying cost, latency and nondeterminism for nothing.
- One do-everything agent that is hard to prompt, specialize and debug, or the opposite: agents added without a reason.
- A full mesh, or peer-to-peer without state tracking, which drops tasks and produces conflicting information.
- Ordering that lives only in a prompt, so the model can skip or reorder mandatory steps.
- Dumping the whole state on every worker, which wastes context and leaks data the worker should not see.
- Per-agent isolated stores with no unified view, or an in-memory dict treated as persistence (lost on restart, unsafe under concurrent writes).
- Writing to external systems without compensations, leaving "charged but never provisioned" states.
- Loops without exits, and parallel specialists without a gather step before the decision.
- Guardrails added late, in the wrong place on the data path, or coding before diagramming.

## Output

Build mode: a Markdown design doc with these sections.

1. Requirement: goal, inputs, outputs, success measure, constraints, side effects.
2. Verdict: automation or agentic, with the one-line reason (who decides the next step).
3. As-is process diagram and the agent candidates found in it.
4. Patterns chosen, the decision-guide answers that led there, and alternatives rejected with reasons.
5. Architecture: topology and why, plus a Mermaid diagram with named data on every edge.
6. Agent specs, one block per agent from the template.
7. State and data flow: schema table (field, owner, ephemeral or persistent, readers), source of truth, hand-off transforms.
8. Failure handling: table per step (failure, ladder rung, compensation, escalation target), plus guardrails and code-enforced invariants.
9. Evaluation and observability (labelled test sets per decision point, logged fields, metrics), plus risks and open questions.

Review mode: findings ranked by severity (blocker, major, minor), each with its location (file:line, diagram node or doc section), the problem, why it matters, and the concrete fix, followed by the checklist items that passed.

## References

- [Anthropic, Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)
- [Anthropic, How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
- [Lilian Weng, LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)
- [Mermaid diagram syntax](https://mermaid.js.org/)
