---
name: agent-prompt-design
description: Write, refine or review system prompts for LLM agents and pipeline steps. Covers the five prompt components (role, task, output format, examples, context), persona design, the four-part agent system prompt, choosing Chain-of-Thought vs ReAct, the four-part ReAct prompt, and one-change-at-a-time refinement against a fixed test set. Use when asked to "write a system prompt for this agent", "improve this prompt", "the agent ignores my instruction", "give the agent a persona", "should this be CoT or ReAct", or "review my prompt".
---

# Agent Prompt Design

Turn a vague instruction into a prompt whose every requirement is stated, structured and checked.
For an agent, the system prompt plus the tool descriptions are the program, so treat them as versioned source code.

## When to use

- Writing a system prompt for an agent, a pipeline step, a router or a judge.
- Output is generic, off-tone, wrongly shaped, or drifts out of role.
- Choosing between a single CoT call, a fixed chain and a ReAct tool loop.
- Reviewing a prompt or prompt template before it ships, or after a model change.

## Procedure

1. Pin down the job before writing a word.
   - Who consumes the output: a human (prose) or code (a fixed schema)?
   - Is the needed data available up front, or only through tools?
   - What does a wrong answer cost, and what latency and cost per call are acceptable?
   - Decompose the task before reaching for a bigger model; simpler steps let a small, cheap model succeed.
2. Pick the reasoning structure.
   - CoT: all data fits in the prompt; one call; reasoning steps, then the answer.
   - Fixed chain: the steps are known in advance; one focused prompt per step (see `llm-pipeline-gates`).
   - ReAct tool loop: the agent must fetch data, compute exactly or act, and the next step depends on what it finds (see `agent-tool-loop`).
3. Draft the five components as labeled sections, using only those the task needs.

   | Component | Controls | Typical content |
   |---|---|---|
   | Role | Tone, register, vocabulary, the lens on the data | "senior cybersecurity analyst writing a formal threat assessment" |
   | Task | The action, its limits and scope | numbered steps, "15 words or less", "recommend exactly one" |
   | Output format | Structure, not content | headings, JSON schema, sentence count |
   | Examples | Style, structure, detail level by demonstration | one or two input/output pairs |
   | Context | Facts and scope the model lacks | definitions, business rules, current date, user data |

4. For an agent, open with the four-part system prompt: who you are, what you do, what you don't do, which tools you have.
   The "don't" line keeps specialists from drifting into each other's jobs.
5. Write the persona like a spec.
   - A concrete identity plus domain plus audience, never an adjective like "be professional".
   - Personality, communication style, signature vocabulary, expertise.
   - Situational or time boundaries ("speaking in 1950, only what you knew then") to stop anachronisms and out-of-scope facts.
   - Pair the persona with a numbered procedure: the role supplies rigor, the procedure supplies structure.
   - A role adds neither facts (use context or tools) nor format compliance (state and check it).
6. For a ReAct prompt, write four parts: role and goal; the THINK/ACT rule (one THINK and one ACT per turn, one tool per ACT, call `final_answer` as soon as the answer is known); each tool with typed parameters, a one-line purpose, an example call and an example result; and one complete multi-turn worked example with observations.
7. Make everything explicit.
   - State hard rules as rules; examples only hint at patterns.
   - Put every needed fact in context; the model cannot know what it was not given.
   - For classification, define every label, give decision rules, say how to treat ambiguous input, and allow an explicit "undeterminable" outcome that names what is missing.
   - Ask for the evidence behind each decision (explanation, critical items, red flags) so errors are visible.
   - Prefer concrete constraints (time, budget, length, audience); they usually move output more than the persona.
   - Suppress default habits with one-line negatives ("Do not end with a follow-up question").
   - Delete conflicting instructions and irrelevant context.
   - Delimit untrusted input, keep it in the user message, and treat it as data.
8. Fix the output format.
   - Code-consumed output gets a fixed JSON schema with enumerated values.
   - For CoT, ask for reasoning first and a fenced JSON block last, then parse only the block.
   - Never trust arithmetic written in prose; route numbers that matter to a calculator tool.
9. Build the test set before refining: 10-20 inputs with expected outputs or criteria, including edge, ambiguous, off-topic and adversarial cases.
   Write one programmatic check per stated requirement (length, sentence count, required keys, allowed labels).
10. Refine one component per iteration against that set.
    Run each case several times, compare the variant side by side with the baseline, and log what changed and its effect.
    Refine when the failure maps to one component; restructure into a chain when fixing one sub-task breaks another.
11. Re-run the full set whenever the model or model version changes.

## Review checklist

- [ ] Persona and standing rules live in the system prompt, not in a user or assistant message.
- [ ] Role is a concrete identity with domain and audience that fits the goal.
- [ ] Agent prompt states who it is, what it does, what it does not do, and which tools it has.
- [ ] Task limits (length, count, scope) are numbers, not adjectives.
- [ ] Output format is explicit; code-consumed output has a fixed schema with enumerated values.
- [ ] Every rule an example demonstrates is also stated as a rule.
- [ ] Facts the answer depends on are in context or reachable through a tool.
- [ ] Each label is defined, with ambiguity rules and an explicit fallback outcome.
- [ ] No two instructions conflict, and no context is irrelevant to the task.
- [ ] Untrusted input is delimited and kept out of the system prompt.
- [ ] Each tool description has name, typed parameters, purpose, example call and example result.
- [ ] ReAct prompt has a complete worked example and a `final_answer` instruction.
- [ ] No step asks the model to do arithmetic that matters without a tool.
- [ ] JSON templates in f-strings have doubled braces, or a template engine is used.
- [ ] Model name lives in one config constant.
- [ ] A fixed test set exists, and each requirement has a check that runs on every change.

## Templates

```python
import json
import re
import statistics

from openai import OpenAI  # any OpenAI-compatible client

client = OpenAI()
MODEL = "your-model-id"  # one config place; model names get deprecated


def call_llm(system: str, user: str, model: str = MODEL) -> str:
    resp = client.chat.completions.create(model=model, messages=[
        {"role": "system", "content": system}, {"role": "user", "content": user}])
    return resp.choices[0].message.content


def render(parts: dict) -> str:
    """Labeled sections make each refinement map to one component."""
    return "\n\n".join(f"## {k.replace('_', ' ').title()}\n{v}" for k, v in parts.items() if v)


BASE = {"role": "You are a ...", "task": "1. ... 2. ...", "output_format": "...",
        "examples": "", "context": "..."}
VARIANTS = {"baseline": {}, "strict_format": {"output_format": "Exactly ONE sentence."}}


def is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


CHECKS = {  # one check per stated requirement
    "one_sentence": lambda o: len(re.split(r"(?<=[.!?])\s+", o.strip())) == 1,
    "json": is_json,
}


def score(parts: dict, cases: list[dict], samples: int = 3) -> dict:
    outs = [call_llm(render(parts), c["input"]) for c in cases for _ in range(samples)]
    rates = {name: sum(map(fn, outs)) / len(outs) for name, fn in CHECKS.items()}
    rates["median_words"] = statistics.median(len(o.split()) for o in outs)
    return rates


# for name, override in VARIANTS.items(): print(name, score({**BASE, **override}, CASES))
```

Four-part agent system prompt:

```text
You are a <specific role> for <audience/system>.
Your sole purpose is to <task>, following these steps: 1. ... 2. ... 3. ...
You do not <adjacent jobs, actions or topics>; if asked, reply "<fixed out-of-scope reply>".
You ONLY have these tools: <tool_a> (when to use it), <tool_b> (when to use it).
```

ReAct skeleton (tool sections repeat per tool):

```text
You are a <role> who solves a TASK in several steps.
## Instructions
- Reply with exactly one message: THINK: <reasoning, ending with the next tool and why>
  then ACT: <tool_name>(<arg>="<value>")
- One tool per ACT. Call final_answer as soon as you know the answer.
## Tools
1. <tool_name>(<arg>: <type>) - <purpose>.
   Example: ACT: <tool_name>(<arg>="...")  Result: OBSERVE: {...}
## Example
USER: <question>
ASSISTANT: THINK: ... ACT: <tool>(...)
USER: OBSERVE: {...}
ASSISTANT: THINK: I have what I need. ACT: final_answer(answer="...")
```

Anthropic Messages API: the system prompt goes in the top-level `system` parameter, not in `messages`.

## Pitfalls

- Making a prompt longer instead of more structured.
- Changing several components at once, so no one knows which change helped.
- Judging a prompt from one run; outputs vary, so sample several.
- Declaring improvement from eyeballed outputs instead of the test set.
- Vague style commands instead of a concrete identity.
- Expecting the persona to enforce format; it keeps the voice and breaks the length rule.
- Relying on an example to impose a rule (an ALL-CAPS example drifts back to mixed case).
- Leaving out a fact and then being surprised the model hedges or invents.
- Using ReAct when all the data fits in the prompt; CoT is cheaper.
- Trusting refined output as correct; refinement improves behavior without guaranteeing accuracy.
- Assuming a prompt tuned for one model transfers unchanged to another.

## Output

- Build mode: the prompt as a template with labeled sections (file or code constant), a test-set file (input plus expected output or criteria), the check functions, and one change-log line per refinement (component changed, check results before and after).
- Review mode: findings ranked by impact, each as `file:line` - component - problem - concrete rewrite, followed by the missing checks to add to the test set.

## References

- [Anthropic, Prompt engineering overview](https://docs.claude.com/en/docs/build-with-claude/prompt-engineering/overview)
- [Wei et al., Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903)
- [Yao et al., ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
- [Anthropic, Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
