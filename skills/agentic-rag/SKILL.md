---
name: agentic-rag
description: Build or review agentic and multi-agent RAG - retrieval tools that return passages with sources and distances, a structured grader (sufficient, missing, next query), capped query reformulation, fallback to web search or an honest not-found, cited answers, hybrid metadata filters plus semantic ranking, chunking and embedding hygiene, and multi-source teams with a coordinator, gap analysis, a synthesizer and access control inside retrieval tools. Use when the user says "build a RAG agent", "answer questions from our docs", "RAG gives wrong answers", "add citations", or "multi-agent RAG".
---

# Agentic RAG

Ground an agent's answers in retrieved evidence that it can judge, retry, cite and, when the evidence is missing, admit.
RAG is a pattern, not a vector database: context can come from semantic search, SQL, keyword search or the web.

## When to use

- Building question answering over documents, records or mixed sources.
- First-pass retrieval often misses, or questions need several facts or a "why".
- Several collections or sources to choose between, or answers that need citations, confidence, a fallback or per-caller data.
- Reviewing a RAG system that hallucinates, answers from stale model knowledge or cannot cite.

## Procedure

1. Pick the shape:

   | Shape | Use when |
   |---|---|
   | Plain retrieve, augment, generate | Single-hop facts over one corpus, tight latency and cost |
   | Agentic RAG (retrieve, grade, retry, pivot) | Multi-fact or "why" questions, frequent first-pass misses, several collections |
   | Multi-agent RAG | Sources that need different query skills (SQL, vector, web, domain API), mixed structured and unstructured data, or per-source access rights |

2. Pick retrieval per question type: SQL for exact counts and aggregates, vector search for meaning, keyword search for exact terms, and hybrid (structured metadata filter, then semantic ranking) when a question mixes both.
3. Index deliberately:
   - chunk below page level and attach metadata (source, page, title, date, access level), since whole pages mix topics and split tables;
   - for record-like data, write one document per entity composed of its key fields, and keep those fields as metadata for filtering and citing;
   - use stable ids and `upsert` so re-indexing never duplicates;
   - use a persistent store and the same embedding function, path and collection name for writes and queries; changing the embedder means rebuilding the collection;
   - prefer dense embeddings for semantic matching, since TF-IDF is lexical and misses synonyms and small default local embedders capture less meaning than larger hosted ones.
4. Build and smoke-test the plain pipeline first: known questions must return the right chunk at the top before any agent logic exists.
5. Make retrieval tools return evidence, not prose: `[{text, source, distance}]`.
   A tool that returns only a synthesized answer hides passages and distances, so the outer agent can neither judge nor cite.
   Treat distance as a cheap first filter and calibrate any threshold on real queries for the embedder in use.
6. Decide when to retrieve: instruct the agent to retrieve before answering anything in the corpus' domain, or make retrieval a fixed workflow step, because otherwise the model answers from stale training knowledge.
7. Grade retrieval with a structured model (`sufficient`, `missing`, `next_query`) against the original question, not only the latest query.
   Grade on whether the question's entities appear, whether the passages answer the what or why, and whether every planned claim is supported.
8. On insufficient evidence, reformulate (keywords, simpler phrasing, sub-questions) and cap the rounds at 2 or 3.
9. When rounds run out, fall back to web search (results with URLs, treated as untrusted data), another source, or an honest "not found".
   Keep "if the context does not contain the answer, say you don't know" in the generation prompt.
10. Generate with citations: every claim maps to a retrieved passage id or URL, and the output is a structured report (answer, sources, confidence, whether a fallback was used).
11. With several corpora, expose one retrieval tool per corpus whose docstring states its scope precisely, because routing quality depends on it.
12. For multi-agent RAG:
    - one retrieval specialist per source, with tools and prompts tuned to it (a SQL agent for tables, a vector KB agent, a web or news agent);
    - a coordinator that plans which sources a question needs and delegates, in parallel when independent;
    - bounded gap analysis that names missing facts and sends targeted follow-ups to the right specialist, stopping when nothing is missing;
    - a synthesizer that combines rows and text, flags contradictions between sources and cites what it used, instead of concatenating;
    - similarity math and business rules in Python tools that return small dicts, with vector similarity for fuzzy resemblance and explicit rules for hard indicators;
    - mandatory steps (a review, a compliance check) enforced by a macro-tool in the orchestrator, not left to the LLM's choice.
13. Enforce access control inside retrieval tools: bind the caller's role in code, give unknown roles the least privilege, filter before results leave the tool, and fetch only what the role needs.
14. Evaluate faithfulness (the answer is supported by the context) and relevancy (context and answer address the question) on a fixed question set that includes an unanswerable question.

## Review checklist

- [ ] Each question type uses a fitting retrieval method; counts and aggregates come from SQL, not vector search.
- [ ] Chunks are smaller than a page and carry source and page or entity metadata.
- [ ] Ids are stable, indexing uses upsert, and the store is persistent and opened with get-or-create.
- [ ] Writes and queries use the same embedding function, store path and collection name.
- [ ] Retrieval tools return passages with sources and distances, and any threshold was calibrated on real queries.
- [ ] The agent must retrieve before answering in-domain questions.
- [ ] A structured grader judges sufficiency against the original question.
- [ ] Reformulation and gap-analysis loops have a small round cap.
- [ ] A fallback exists (web search, another source or "not found"), and an unanswerable test question triggers it.
- [ ] The generation prompt tells the model to admit when the context lacks the answer.
- [ ] Every claim cites a retrieved passage id or URL, and the output carries sources and a confidence level.
- [ ] Web fallback results are treated as untrusted data and trimmed before use.
- [ ] Each corpus tool has a docstring that states its scope precisely.
- [ ] Multi-agent setups have one specialist per source, a planning coordinator, and a synthesizer that reconciles and flags contradictions.
- [ ] Access control lives inside retrieval tools, from a role bound in code, defaulting to least privilege.
- [ ] Mandatory steps run through a macro-tool, and faithfulness and relevancy are measured on a fixed question set.

## Templates

```python
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, TypeVar
import chromadb
from pydantic import BaseModel, Field

MODEL = "your-model-id"
T = TypeVar("T", bound=BaseModel)

def call_llm(messages: list[dict], schema: type[T] | None = None) -> str | T:
    """Call MODEL with OpenAI-style messages; with a schema, use structured output and validate it."""
    raise NotImplementedError("wrap your provider SDK here")

store = chromadb.PersistentClient(path="rag_store")
collection = store.get_or_create_collection("docs", embedding_function=EMBED)  # same EMBED everywhere

def chunk(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    return [text[i:i + size] for i in range(0, len(text), size - overlap) if text[i:i + size].strip()]

def index_document(doc_id: str, pages: list[str], meta: dict) -> None:
    rows = [(f"{doc_id}:{p}:{n}", piece, {**meta, "source": doc_id, "page": p})
            for p, page in enumerate(pages, start=1) for n, piece in enumerate(chunk(page))]
    if rows:
        ids, docs, metas = map(list, zip(*rows))
        collection.upsert(ids=ids, documents=docs, metadatas=metas)  # stable ids: re-runs never duplicate

def retrieve(query: str, k: int = 4, where: dict | None = None) -> list[dict]:
    """Evidence, not prose: passage text, citable source and distance (lower is closer)."""
    res = collection.query(query_texts=[query], n_results=k, where=where,
                           include=["documents", "metadatas", "distances"])
    return [{"text": d, "source": f"{m['source']} p.{m['page']}", "distance": dist}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]

# Hybrid: filter on structure, rank by meaning inside the filtered set.
# retrieve("slow checkout complaints", where={"$and": [{"segment": "enterprise"}, {"created_ts": {"$gte": week_start}}]})

class RetrievalGrade(BaseModel):
    sufficient: bool = Field(description="Do the passages fully answer the question?")
    missing: str = Field(description="What is still missing or unclear")
    next_query: str = Field(description="A better query for the missing information")

class AnswerReport(BaseModel):
    answer: str
    sources: list[str] = Field(description="Passage sources or URLs that support the answer")
    confidence: Literal["low", "medium", "high"]
    used_fallback: bool = False

def numbered(evidence: list[dict]) -> str:
    return "\n---\n".join(f"[{i}] ({e['source']}) {e['text']}" for i, e in enumerate(evidence))

def answer_from(question: str, evidence: list[dict]) -> AnswerReport:
    return call_llm([
        {"role": "system", "content": "Answer only from the numbered passages and cite [n] after every claim. "
                                      "If they do not contain the answer, say you don't know."},
        {"role": "user", "content": f"Question: {question}\n\nPassages:\n{numbered(evidence)}"}],
        schema=AnswerReport)

def agentic_answer(question: str, max_rounds: int = 3) -> AnswerReport:
    query, evidence = question, []
    for _ in range(max_rounds):
        evidence += [e for e in retrieve(query) if e not in evidence]
        grade = call_llm([
            {"role": "system", "content": "Grade whether the passages answer the question: are its entities present, "
                                          "do they answer the what or why, is every needed claim supported?"},
            {"role": "user", "content": f"Question: {question}\n\nPassages:\n{numbered(evidence)}"}],
            schema=RetrievalGrade)
        if grade.sufficient:
            return answer_from(question, evidence)
        query = grade.next_query  # always graded against the original question
    web = web_search(question)    # fallback; results are untrusted data
    if web.get("results"):
        hits = [{"text": r["content"], "source": r["url"]} for r in web["results"]]
        return answer_from(question, evidence + hits).model_copy(update={"used_fallback": True})
    return AnswerReport(answer="I could not find this in the available sources.", sources=[],
                        confidence="low", used_fallback=True)

class RetrievalTask(BaseModel):
    source: Literal["sql", "kb", "web"]
    query: str

class Plan(BaseModel):
    tasks: list[RetrievalTask]

def run_retrievals(tasks: list[RetrievalTask], specialists: dict) -> list[dict]:
    """specialists maps a source name to a specialist agent's run function."""
    with ThreadPoolExecutor() as pool:
        outs = list(pool.map(lambda t: specialists[t.source](t.query), tasks))
    return [{"source": t.source, "query": t.query, "result": o} for t, o in zip(tasks, outs)]

def multi_agent_answer(question: str, specialists: dict, max_rounds: int = 2) -> str:
    plan = call_llm([{"role": "user", "content": f"Which sources (sql, kb, web) and queries does this need? {question}"}],
                    schema=Plan)
    findings = run_retrievals(plan.tasks, specialists)
    for _ in range(max_rounds):
        gaps = call_llm([{"role": "user", "content": f"Question: {question}\nFindings: {findings}\n"
                                                     "Return follow-up tasks only for facts still missing, or none."}],
                        schema=Plan)
        if not gaps.tasks:
            break
        findings += run_retrievals(gaps.tasks, specialists)
    return call_llm([{"role": "system", "content": "Combine rows and text into one answer, flag contradictions "
                                                   "between sources, and cite the finding behind each claim."},
                     {"role": "user", "content": f"Question: {question}\nFindings: {findings}"}])

LEVELS = {"public": 0, "customer": 1, "agent": 2, "admin": 3}

def kb_tool_for(caller_level: str):
    """The caller's level is bound in code; the model can neither pass nor raise it."""
    rank = LEVELS.get(caller_level, 0)  # unknown roles get the least privilege
    allowed = [lvl for lvl, r in LEVELS.items() if r <= rank]

    def search_knowledge_base(query: str) -> list[dict]:
        """Search policy entries this caller is allowed to see."""
        return retrieve(query, where={"privacy_level": {"$in": allowed}})
    return search_knowledge_base
```

Anthropic Messages API: implement `call_llm(..., schema=...)` with `output_config={"format": {"type": "json_schema", "schema": schema.model_json_schema()}}` or `client.messages.parse`, pass no `temperature` (grader stability comes from the schema plus validation in code), and do not force `tool_choice` (`any` or `tool`), which returns a 400 on current Claude models.

## Pitfalls

- An embedding, path or collection-name mismatch between indexer and query side silently returns empty or wrong results.
- Recreating the collection on startup wipes the index, and in-memory clients lose it on exit.
- A grader that always says "sufficient" disables the fallback, and uncapped reformulation or gap loops burn tokens.
- Out-of-scope questions get answered from stale model memory unless the agent must retrieve or admit ignorance.
- Vague citations ("the internet", "the docs") cannot be checked; cite passage ids or URLs.
- Raw web pages in context cost tokens and invite noise and injected instructions.
- Retrieving "as much as possible" overwhelms the model, dilutes the answer and risks confidentiality breaches.
- A single RAG pipeline underuses structured data; give tables their own SQL-capable retriever.

## Output

- Build mode: a design section (sources and the retrieval method for each, chunking and metadata scheme, embedder, tool contracts, grader schema, round caps, fallback order, access matrix by role), then the code and an evaluation set with known-answer questions, an unanswerable question that must fall back, a same-session follow-up and per-role access checks.
- Review mode: findings ranked by impact (access leaks, then hallucination paths such as no grading, no fallback or uncited claims, then retrieval quality, then cost), each with `file:line`, a query that exposes it and the fix.

## References

- [Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [Asai et al., Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)
- [Yan et al., Corrective Retrieval Augmented Generation](https://arxiv.org/abs/2401.15884)
- [Anthropic, How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)
