---
name: agent-tool-loop
description: Build or review a tool-calling agent loop and its tools. Covers tool names, docstrings and typed arguments as prompts, loop invariants (tool-call turn appended before results, one result per tool_call_id, iteration cap, errors as observations, small JSON-serializable results), stop conditions and final_answer gates, state-machine structure with snapshots, tools that never crash, business rules enforced in code, and safe arithmetic. Use when asked to "build an agent with tools", "add a tool to my agent", "review my tool loop", "my agent loops forever", or "the agent calls the wrong tool".
---

# Agent Tool Loop

Build the loop that lets a model request actions while your code executes them, validates them and decides when to stop.
The model only emits text; every side effect happens because the orchestrator chose to run it, so limits, validation and permissions live there.

## When to use

- Building an agent that calls functions, APIs, databases or search through native function calling or a ReAct text format.
- Adding a tool to an existing agent, or writing its description.
- Reviewing loop code for hangs, rejected API calls, crashes, runaway cost or unsafe execution.
- Not needed when one prompt answers from general knowledge, or when the steps are fixed (hard-code a chain instead).

## Procedure

1. Confirm a loop is warranted: live or private data, exact computation, or actions the model must choose between.
   If the steps are known in advance, write a fixed chain; if an action is destructive (delete, pay, send), require validation or human approval in code.
2. Design each tool as a prompt.
   - The name and description say exactly what it does and when to use it, including when not to.
   - Parameters are typed, minimal, with sensible defaults, enums for closed sets, and documented formats ("ISO date YYYY-MM-DD").
   - Document the result shape and the error cases; for ReAct text tools, add an example call and example result.
3. Make every tool total: wrap fallible calls in try/except, log the traceback for yourself, and return a readable error object for the model, never `None` or a raw exception.
4. Keep results small and JSON-serializable: select fields, summarize large payloads, cap the size, and serialize with `default=str` for dates and decimals.
5. Enforce business rules and resource limits inside the tool or orchestrator, not only in the prompt.
   Validate arguments against the domain (date inside the trip, amount within the refund policy, id exists) and re-check limits after the run.
6. Use deterministic tools for exactness: a safe arithmetic evaluator for every number that matters.
   Never pass model text to `eval`, `exec`, a shell or SQL without guards: an AST allowlist, parameterized read-only queries, or a sandbox with timeouts and no secrets in scope.
7. Write the loop with these invariants.
   - Append the assistant message that carries the tool calls before any tool results.
   - Return exactly one tool result per `tool_call_id`, including unknown tools, malformed arguments and failed tools.
   - Execute every call in a parallel batch; dependent calls arrive in the next iteration.
   - Return errors as observations so the model can correct itself on the next turn.
   - Cap iterations and fail loudly (raise or return a marked failure) when the cap is hit.
8. Define the stop condition explicitly: a plain-text reply with no tool calls, or a `final_answer` tool.
   Detect it from the parsed tool name, never by substring.
   Optionally gate `final_answer`: validate its payload and run your checks, and return failures as an observation so the loop continues.
9. When the flow branches or will grow (retrieval, validation, approval), structure it as a state machine: prepare messages, call the LLM, run tools, route.
   Use a typed state, return partial non-mutating updates, clear pending tool calls after running them, and keep a snapshot per step.
10. Log every step (tool, arguments, result size, latency, tokens); the trace is your debugging and trajectory-evaluation artifact.
11. Test from the bottom up: call each tool directly, test step functions with hand-built state, test the parser with strings the model actually emits, develop against mocks, then evaluate the whole agent (see `agent-evaluation`).
12. Audit tool coverage against the questions: an agent cannot report a cause that no tool lets it observe.

## Review checklist

- [ ] The assistant tool-call message is appended before the tool results.
- [ ] Every `tool_call_id` gets exactly one tool message, including unknown tools and bad JSON arguments.
- [ ] All calls in a parallel batch are executed, not just the first.
- [ ] The loop has an iteration cap that raises or reports failure when hit.
- [ ] Tool exceptions are caught and returned as error observations; the loop never crashes on a tool.
- [ ] Tool results survive `json.dumps` and are bounded in size.
- [ ] Termination uses the parsed tool name or absence of tool calls, not a substring match.
- [ ] Pending tool calls are cleared after execution, so the router cannot loop forever.
- [ ] State updates return new lists instead of mutating earlier snapshots.
- [ ] Each tool has a precise description, typed parameters and documented formats and errors.
- [ ] Business rules and limits are enforced in tool or orchestrator code, not only stated in the prompt.
- [ ] Destructive actions require validation or human approval.
- [ ] No model text reaches `eval`, `exec`, a shell or SQL without an allowlist, parameters or a sandbox.
- [ ] Arithmetic that matters goes through a deterministic tool.
- [ ] Every run logs tool calls, results, steps and tokens.
- [ ] Shared resources (client, DB handle) are injected, not rebuilt on every step.

## Templates

```python
import ast
import copy
import json
import logging
import operator as op
from typing import TypedDict

from openai import OpenAI  # any OpenAI-compatible client with tool calling

logger = logging.getLogger(__name__)
client = OpenAI()
MODEL = "your-model-id"
MAX_STEPS, MAX_RESULT_CHARS = 10, 4000


def issue_refund(order_id: str, amount: float) -> dict:
    """Total tool: business rules enforced here, errors returned as data."""
    try:
        order = ORDERS_DB.get(order_id)  # your data access
    except Exception:
        logger.exception("order lookup failed for %s", order_id)
        return {"error": "Order service unavailable. Try again later."}
    if order is None:
        return {"error": f"Order '{order_id}' not found."}
    if not order["refundable"] or amount > order["total"]:
        return {"error": f"Refund of {amount} violates policy for order {order_id}."}
    return {"order_id": order_id, "refunded": amount, "status": "pending_approval"}


_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.USub: op.neg}


def calculator(expression: str) -> float:
    """Exact arithmetic on + - * / and unary minus; rejects everything else."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"Unsupported expression: {expression!r}")
    return float(ev(ast.parse(expression, mode="eval").body))


REGISTRY = {"issue_refund": issue_refund, "calculator": calculator}
TOOLS = [{"type": "function", "function": {
    "name": "issue_refund",
    "description": "Refund part or all of an order. Use only after the user names the order. "
                   "Returns the refund status, or an error if the order is missing or the "
                   "amount violates the refund policy.",
    "parameters": {"type": "object", "properties": {
        "order_id": {"type": "string", "description": "Order id, e.g. 'A-1042'"},
        "amount": {"type": "number", "description": "Refund amount in USD"}},
        "required": ["order_id", "amount"]}}}]  # add the calculator schema the same way


def run_tool(name: str, raw_args: str) -> str:
    """Always returns a JSON string; never raises."""
    fn = REGISTRY.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool '{name}'. Available: {sorted(REGISTRY)}"})
    try:
        result = fn(**json.loads(raw_args or "{}"))
    except Exception as err:  # bad JSON, bad arguments, tool failure
        logger.exception("tool %s failed", name)
        return json.dumps({"error": f"{name} failed: {type(err).__name__}: {err}"})
    text = json.dumps(result, default=str)
    return text if len(text) <= MAX_RESULT_CHARS else json.dumps(
        {"truncated": True, "preview": text[:MAX_RESULT_CHARS]})


class AgentState(TypedDict):
    query: str
    instructions: str
    messages: list
    pending_calls: list
    steps: int


def prepare(s: AgentState) -> dict:
    return {"messages": [{"role": "system", "content": s["instructions"]},
                         {"role": "user", "content": s["query"]}]}


def call_model(s: AgentState) -> dict:
    msg = client.chat.completions.create(model=MODEL, messages=s["messages"],
                                         tools=TOOLS).choices[0].message
    return {"messages": s["messages"] + [msg.model_dump(exclude_none=True)],  # tool-call turn first
            "pending_calls": msg.tool_calls or [], "steps": s["steps"] + 1}


def run_tools(s: AgentState) -> dict:
    results = [{"role": "tool", "tool_call_id": c.id,
                "content": run_tool(c.function.name, c.function.arguments)}
               for c in s["pending_calls"]]  # one result per id, whole batch
    return {"messages": s["messages"] + results, "pending_calls": []}  # clear, or it loops


def route(s: AgentState) -> str:
    if s["steps"] >= MAX_STEPS:
        raise RuntimeError(f"No final answer after {MAX_STEPS} model calls")
    return "run_tools" if s["pending_calls"] else "END"


STEPS = {"prepare": prepare, "call_model": call_model, "run_tools": run_tools}
NEXT = {"prepare": lambda s: "call_model", "call_model": route, "run_tools": lambda s: "call_model"}


def run_agent(query: str, instructions: str) -> tuple[AgentState, list]:
    state: AgentState = {"query": query, "instructions": instructions,
                         "messages": [], "pending_calls": [], "steps": 0}
    snapshots, current = [], "prepare"
    while current != "END":
        state = {**state, **STEPS[current](state)}
        snapshots.append({"step": current, **copy.deepcopy(state)})  # per-step trace
        current = NEXT[current](state)
    return state, snapshots  # answer: state["messages"][-1]["content"]
```

Anthropic Messages API: tools are `{name, description, input_schema}`, the loop continues while `stop_reason == "tool_use"`, you append `response.content` as the assistant turn, each `tool_use` block carries `id`, `name` and an already-parsed `input` dict, and all results go back in one user message of `tool_result` blocks (`tool_use_id`, `content`, `is_error: true` on failure).

## Pitfalls

- Skipping an unknown tool silently, which leaves a `tool_call_id` unanswered and the next API call rejected.
- Reading `content` on a tool-call turn; it is empty, and the calls are in `tool_calls`.
- No iteration cap, so a model that keeps calling tools spins forever and burns budget.
- Forgetting to clear pending calls, so the router returns to the tool step forever.
- Mutating `state["messages"]` in place, which corrupts earlier snapshots.
- A misspelled key in a step's update dict that a schema filter silently drops.
- Returning datetimes, numpy types or custom objects that break `json.dumps` mid-run.
- Huge tool results that flood the context window and raise cost.
- Vague tool descriptions; when tool selection is poor, fix the descriptions before blaming the model.
- Trusting the model to respect limits stated only in the prompt.
- `eval()` in a calculator tool, which is arbitrary code execution.
- Regex-parsed free-text actions in production; prefer native function calling or JSON arguments.

## Output

- Build mode: tool functions with schemas and unit tests, the loop or state machine with the invariants above, a trace log per run, and a short list of test queries for `agent-evaluation`.
- Review mode: findings ranked by severity (crash or hang, rejected API call, unsafe execution, rule bypass, cost, quality), each as `file:line` - violated invariant - concrete fix.

## References

- [Yao et al., ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [Anthropic, Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents)
- [Anthropic, Tool use overview](https://docs.claude.com/en/docs/agents-and-tools/tool-use/overview)
- [OpenAI, Function calling](https://platform.openai.com/docs/guides/function-calling)
- [Hugging Face, smolagents documentation](https://huggingface.co/docs/smolagents)
