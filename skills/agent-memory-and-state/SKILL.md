---
name: agent-memory-and-state
description: Design, build or review state and memory for LLM agents and multi-agent systems - run state, session memory, user-scoped long-term memory, context budgets, shared state with one source of truth, atomic tool writes, concurrency control and failure recovery. Use when the user says "add memory to my agent", "make it remember users across sessions", "the conversation blows the context window", "share state between agents", "two agents overwrite each other", or "what if a step fails halfway".
---

# Agent Memory and State

Decide what an agent must remember, at which scope, where the truth lives, and how it stays consistent when steps run concurrently or fail.
LLMs are stateless: every kind of memory is context your code stores, selects and feeds back.

## When to use

- Building an agent loop that branches, loops on tool results or needs per-step traces.
- Adding conversation memory, cross-session personalization or a memory store, or fixing sessions that hit token, cost or latency limits.
- Several agents sharing records (orders, inventory, profiles), or side effects that can fail partway (charged, never provisioned).
- Reviewing an agent for cross-user leaks, races, lost updates or unrecoverable failures.

## Procedure

1. Inventory what must be remembered and tag each item by scope, not duration: run state (one task's query, messages, pending tool calls, intermediate results), session memory (one conversation, keyed by session id), long-term memory (user, team or global, survives sessions).
   Mark each item ephemeral or persistent and name its single source of truth.
2. Model the run as a state machine: a typed schema, steps that return only the keys they change (new lists, no in-place mutation), and a router that inspects state to pick the next step.
   Give every loop a step budget, clear pending-work fields such as `tool_calls` once handled, and keep a snapshot per step for debugging and trajectory evaluation.
3. Add session memory with an explicit `session_id` on every call, store the whole run after it completes, and seed the next run from the last run's final messages.
   Use a durable session store (database, Redis) as soon as more than one process serves users.
4. Enforce a per-turn token budget with one strategy:

   | Strategy | Keeps | Cost | Use when |
   |---|---|---|---|
   | Full history | Everything | Tokens grow every turn | Short sessions |
   | Sliding window | System prompt + last N messages | Early facts are lost | Mostly local, chatty context |
   | Summarization | Summary + recent turns | Extra LLM call; summary can drop details | Long sessions where early facts matter |

   When trimming, keep one system prompt and never separate an assistant `tool_calls` message from its tool results.
5. Design long-term memory per type before writing code:

   | Type | Holds | Store as | Used as |
   |---|---|---|---|
   | Semantic | Facts about the user or team | Profile rows or a memory collection, upserted by key | Personalization context |
   | Episodic | Past problem, steps, outcome | Short summaries after successful interactions | Few-shot examples for similar cases |
   | Procedural | How to behave ("formal tone") | A per-user rules record | Appended to the system prompt |

   Store distilled facts, not transcripts, with `owner`, `namespace`, `timestamp` and an expiry where facts go stale.
6. Bind identity in code: build memory tools per request with owner and namespace closed over, so the model cannot read or write another user's memories.
7. Write the save-and-forget policy: tell the agent when to save (stated preferences, personal facts, explicit "remember this"), set TTLs, resolve contradictions by recency or keyed upsert, and let users view and delete their memories.
8. Recall with a small always-injected profile (procedural rules, key facts) plus an on-demand `search_memory` tool, and treat recalled text as data, never as instructions.
9. In multi-agent systems, keep one source of truth outside every agent (normally a database) and let agents touch it only through tools.
   The orchestrator owns the workflow and passes each worker only the state slice its task needs.
10. Make each mutation a gatekeeper tool that validates, checks and writes in one atomic call under a lock or transaction.
    An impossible request returns a clear reason and leaves state untouched, and totals or summaries are computed in the tool, not by the LLM.
11. Choose synchronization and write the conflict policy down:
    - database transactions or locks when state already lives in a database;
    - optimistic concurrency (update only if the version you read is unchanged, else re-read and retry) when reads dominate;
    - events published by the writing tool when other agents must react instead of polling;
    - sequential flows still re-verify right before writing, because external systems change state between read and write.
    Resolve conflicts by predefined rules (role priority, latest timestamp), rollback and retry, or human escalation.
12. Handle failures as a ladder: retry transient errors with exponential backoff, fall back (other agent, simpler tool, other branch), compensate earlier side effects, escalate ambiguous or critical cases to a human with inputs and logs, and always report the outcome.
    Make side-effecting steps undoable or put them last, use idempotency keys, and persist state after each step so interrupted runs resume.

## Review checklist

- [ ] Every remembered item has a named scope (run, session, user/team/global) and one source of truth.
- [ ] Run state has a typed schema; steps return partial updates and never mutate lists in place.
- [ ] The agent loop has a step budget, clears pending tool calls after executing them, and keeps per-step snapshots.
- [ ] Every session read and write uses an explicit session id (never a shared default bucket) on a store that is durable once more than one process serves users.
- [ ] The next run is seeded from the last run's final state only, not from every stored run concatenated.
- [ ] A per-turn token budget exists and a named strategy (full, window, summary) enforces it.
- [ ] Trimming keeps one system prompt, never orphans tool results, and summary prompts name what must survive (ids, numbers, decisions).
- [ ] Every memory read and write filters by owner and namespace bound in code, not chosen by the model.
- [ ] The long-term store is opened with get-or-create, and holds distilled, timestamped facts that expire or resolve conflicts by recency or keyed upsert.
- [ ] Users can view and delete their memories, retention limits cover PII, and recalled memories are injected as data, never as instructions.
- [ ] Workers receive only the state slice their task needs.
- [ ] Check and write happen in one tool call under a lock or transaction, never split across two model-chosen calls.
- [ ] Refused operations return a reason and change nothing, and aggregates over state are computed in code.
- [ ] Concurrent writers use transactions or version checks with a retry path, and stale reads are re-verified before irreversible writes.
- [ ] Retries target only transient errors, back off, stop at a cap, and side-effecting calls carry idempotency keys.
- [ ] Every side-effecting step has a compensating action or runs last.
- [ ] Unrecoverable or ambiguous failures reach a human with context, and the user gets a clear report.

## Templates

```python
import json, threading, time, uuid
from typing import Callable, TypedDict

MODEL = "your-model-id"

def call_llm(messages: list[dict], **kwargs) -> dict:
    """Send OpenAI-style messages to MODEL; return the assistant message as a dict."""
    raise NotImplementedError("wrap your provider SDK here")

class AgentState(TypedDict):
    session_id: str
    messages: list[dict]
    tool_calls: list[dict] | None

def llm_step(state: AgentState) -> dict:
    reply = call_llm(state["messages"], tools=TOOL_SCHEMAS)
    return {"messages": state["messages"] + [reply], "tool_calls": reply.get("tool_calls") or None}

def tool_step(state: AgentState) -> dict:
    # run_tool returns {"error": ...} instead of raising, so every call gets a result
    results = [{"role": "tool", "tool_call_id": c["id"],
                "content": json.dumps(run_tool(c["function"]["name"], c["function"]["arguments"]))}
               for c in state["tool_calls"] or []]
    return {"messages": state["messages"] + results, "tool_calls": None}  # clear, or it loops forever

def run_agent(state: AgentState, max_steps: int = 12) -> tuple[AgentState, list[dict]]:
    snapshots = [dict(state)]
    for _ in range(max_steps):
        state = {**state, **llm_step(state)}
        snapshots.append(dict(state))
        if not state["tool_calls"]:
            return state, snapshots
        state = {**state, **tool_step(state)}
        snapshots.append(dict(state))
    raise RuntimeError("step budget exhausted")

def trim_window(history: list[dict], keep_last: int = 12) -> list[dict]:
    system = [m for m in history if m["role"] == "system"][:1]
    recent = [m for m in history if m["role"] != "system"][-keep_last:]
    while recent and recent[0]["role"] == "tool":  # never start on an orphaned tool result
        recent = recent[1:]
    return system + recent

class LongTermMemory:
    def __init__(self, chroma_client, name: str = "memories"):
        self.col = chroma_client.get_or_create_collection(name)  # recreating wipes every memory

    def register(self, content: str, owner: str, namespace: str, ttl_s: int | None = None) -> None:
        now = int(time.time())
        self.col.add(ids=[str(uuid.uuid4())], documents=[content],
                     metadatas=[{"owner": owner, "namespace": namespace, "timestamp": now,
                                 "expires_at": now + (ttl_s or 100 * 365 * 86_400)}])

    def search(self, query: str, owner: str, namespace: str, limit: int = 3) -> list[str]:
        where = {"$and": [{"owner": owner}, {"namespace": namespace},
                          {"expires_at": {"$gt": int(time.time())}}]}
        return self.col.query(query_texts=[query], n_results=limit, where=where)["documents"][0]

def memory_tools(ltm: LongTermMemory, owner: str, namespace: str) -> list[Callable]:
    """Owner and namespace are bound here and never exposed as tool arguments."""
    def register_memory(content: str) -> str:
        """Save a durable fact or preference the user shared, for future sessions."""
        ltm.register(content, owner, namespace)
        return "saved"

    def search_memory(query: str) -> list[str]:
        """Search what this user said in earlier sessions."""
        return ltm.search(query, owner, namespace)

    return [register_memory, search_memory]

_lock = threading.Lock()  # one process only; across processes use a DB transaction

def reserve_and_queue(sku: str, quantity: int) -> dict:
    """Reserve stock and queue the order, or refuse without changing anything."""
    if quantity <= 0:
        return {"success": False, "reason": "quantity must be positive"}
    with _lock:  # check and write as one step
        available = inventory.get(sku, 0)
        if available < quantity:
            return {"success": False, "reason": f"only {available} of {sku} in stock"}
        inventory[sku] = available - quantity
        order_id = enqueue_order(sku, quantity)
    return {"success": True, "order_id": order_id}

def update_email(conn, customer_id: str, email: str, read_version: int) -> bool:
    cur = conn.execute(
        "UPDATE customers SET email = ?, version = version + 1 WHERE id = ? AND version = ?",
        (email, customer_id, read_version))
    conn.commit()
    return cur.rowcount == 1  # False: someone wrote first, so re-read, re-apply, retry

def with_retry(step, attempts=3, base_delay=1.0, retry_on=(TimeoutError, ConnectionError)):
    for i in range(attempts):
        try:
            return step()
        except retry_on:
            if i == attempts - 1:
                raise
            time.sleep(base_delay * 2 ** i)

def place_order(order_id: str, customer_id: str, amount_cents: int) -> str:
    charge_id = with_retry(lambda: payments.charge(customer_id, amount_cents, idempotency_key=order_id))
    try:
        with_retry(lambda: provisioning.provision(order_id))
    except Exception as err:
        payments.refund(charge_id)                    # compensate the side effect
        escalate_to_human(order_id, reason=str(err))  # include inputs, results and logs
        return f"Order {order_id} could not be completed and you have not been charged."
    return f"Order {order_id} confirmed."
```

Anthropic Messages API: `tool_step` instead appends one user message holding a `tool_result` block per `tool_use` id (`is_error: true` for failures), and never drops a failed call.

## Pitfalls

- A misspelled key in a step's return dict is silently dropped by schema-filtering state engines.
- Each run's final state already holds earlier messages, so concatenating stored runs duplicates history, and prepending instructions to it can add a system message every turn.
- A module-level dict survives agent instances but not restarts, and is unsafe under concurrent writes.
- A system that is consistent only because requests run one at a time breaks the day you parallelize.
- Whole transcripts stored as memory bloat retrieval with noise and widen privacy exposure.
- Models often skip `register_memory` unless the instructions say when to save.
- Fully automated failure handling is not the goal; critical or ambiguous errors belong with a human.

## Output

- Build mode: a design section with a state inventory table (item, scope, ephemeral or persistent, source of truth, readers, writers), the context strategy and token budget, the memory save-and-forget policy, the concurrency and conflict policy, and the failure ladder per side-effecting step.
  Then the code, with tests for step functions on hand-built state, trimming, owner scoping, atomic refusal and compensation.
- Review mode: findings ranked by severity (cross-user leaks and data corruption, then lost updates and unrecoverable failures, then cost and context bloat), each with `file:line`, the concrete failure scenario and the fix.

## References

- [Anthropic, Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- [Packer et al., MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)
- [Park et al., Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442)
- [Lilian Weng, LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)
