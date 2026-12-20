# Agentic AI Skills for Claude Code

Eleven Claude Code skills for designing, building and reviewing LLM agents and multi-agent systems.
Each skill works in two modes:

- **Build mode** walks Claude through a procedure, with templates and an output contract.
- **Review mode** checks your existing code against a checklist and ranks the findings by severity.

Every skill also lists common pitfalls and links to public references.

## Why these skills

I wrote these while building four agentic systems end to end:

- a multi-agent trip planner;
- a routed project-management workflow with evaluator agents;
- a RAG research agent with web fallback and long-term memory;
- a multi-agent sales system for inventory, quoting and orders.

The same lessons kept coming back, so the skills encode them as procedures instead of advice.
Two examples:

- **Enforce the workflow in code, not only in the prompt.** A model will skip a required step and still give a confident reply. A check that refuses the final answer until every step has run fixes that.
- **Evaluator agents need exact criteria.** An LLM judge given a loose description of the expected format will approve output that is close but wrong. Spell out the exact labels and order you need.

## The skills

| Skill | Use it for | Try it with |
|-------|------------|-------------|
| [agentic-system-design](skills/agentic-system-design/SKILL.md) | Designing a system from a requirement: automation or agent, which pattern, one agent or several, agent specs, and a design doc with a Mermaid diagram | "Design a system that triages support emails and drafts replies. One agent or several?" |
| [agent-prompt-design](skills/agent-prompt-design/SKILL.md) | Writing and refining system prompts: their components, chain-of-thought or ReAct, one change at a time | "Review the system prompt in research_agent.py and tighten it." |
| [agent-tool-loop](skills/agent-tool-loop/SKILL.md) | Building or reviewing a tool-calling loop and its tools: loop invariants, step caps, errors returned as observations | "Review the tool loop in agent.py for missing caps and error handling." |
| [llm-pipeline-gates](skills/llm-pipeline-gates/SKILL.md) | Structured output contracts and gated prompt chains: a Pydantic model per stage, format, content and logic gates, a failure policy | "Split this one large prompt into a chain with validated stages." |
| [agent-routing](skills/agent-routing/SKILL.md) | Routers and classify-then-act steps: closed label sets, validation in code, a fallback branch, cascading | "Add a router that sends billing, technical and sales emails to different handlers." |
| [agent-fanout-patterns](skills/agent-fanout-patterns/SKILL.md) | Parallelization and orchestrator-workers: dependency checks, aggregation, plan validation, synthesis | "Run these three document checks in parallel and merge the results." |
| [evaluator-optimizer-loop](skills/evaluator-optimizer-loop/SKILL.md) | Generate, evaluate and revise loops, and test-driven repair, with caps and an explicit failure state | "Add a critique-and-revise loop to the summary step, with a stop condition." |
| [agent-memory-and-state](skills/agent-memory-and-state/SKILL.md) | Memory scoped to a run, a session or a user, shared state across agents, atomic writes | "Add per-user long-term memory to my chat agent." |
| [agent-data-tools](skills/agent-data-tools/SKILL.md) | Safe access to HTTP APIs, MCP servers, web search and SQL databases | "Give my agent read-only SQL access to the orders database." |
| [agentic-rag](skills/agentic-rag/SKILL.md) | Agentic and multi-agent RAG: graded retrieval, bounded query rewriting, fallback, citations, access control | "Make my RAG pipeline grade its retrieval and fall back to web search." |
| [agent-evaluation](skills/agent-evaluation/SKILL.md) | Evaluation suites: response, step and trajectory checks, test case design, calibrated LLM judges, cost tracking | "Build an evaluation suite for my support agent, with an LLM judge." |

Claude picks a skill up automatically when your request matches its description.
You can also call one by name, for example `/agentic-ai-skills:agent-routing`.

## Suggested flow

1. Use `agentic-system-design` to decide the shape of the system.
2. Use `agent-prompt-design` and `agent-tool-loop` for each agent.
3. Add pattern skills as the design calls for them: `llm-pipeline-gates`, `agent-routing`, `agent-fanout-patterns`, `evaluator-optimizer-loop`.
4. Add capability skills as needed: `agent-memory-and-state`, `agent-data-tools`, `agentic-rag`.
5. Run `agent-evaluation` before shipping and after every change.

## Install

In Claude Code, add this repository as a marketplace and install the plugin:

```text
/plugin marketplace add thinkingraven/agentic-ai-skills
/plugin install agentic-ai-skills@thinkingraven
```

To use only some of the skills, copy the folders you want from `skills/` into `~/.claude/skills/`, or into a project's `.claude/skills/` folder to share them with a team.

## Provider notes

The templates use an OpenAI-style chat and tool-calling shape behind a thin `call_llm` helper and a `MODEL` constant, so they port to any provider.
Where the Anthropic Messages API differs, each skill says how.
The newest Claude models reject `temperature` and forced `tool_choice` (`any` or `tool`).
For those models, the skills get deterministic output from enforced output schemas and validation in code instead.

## About

Written by Vishal Bhardwaj ([thinkingraven.com](https://thinkingraven.com)), with the help of Claude Code.
The patterns come from public work, credited in each skill's References section, and from my own experience building these systems.

Licensed under the [MIT License](LICENSE).
