"""Part D: the prompt builder, the deterministic mock LLM and answer(query).

build_prompt(query, chunks, history) -> one prompt string with the labelled sections
    Goal, Context, Constraint, Format, Example (static parts read from prompts/system_prompt.md).
mock_llm(prompt) -> deterministic answer built only from the first Context chunk, ending with its tag.
answer(query) -> retrieve, check MIN_SCORE, build the prompt and call mock_llm.
No network service is ever called.
"""
import os
import re

from src.rag import retrieve

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
NO_POLICY = "No policy found for this question."
INSUFFICIENT = "INSUFFICIENT CONTEXT"
# Minimum top-1 cosine score for the context to count as sufficient (evidence in docs/rag_report.md).
MIN_SCORE = 0.20
MAX_WORDS = 80
_STOP = {"the", "a", "an", "is", "are", "i", "my", "do", "does", "to", "of", "for", "and", "or", "in", "on",
         "it", "be", "can", "what", "how", "any", "me", "was", "after", "who", "get", "will"}


def _static_sections():
    with open(SYSTEM_PROMPT_PATH, encoding="utf-8") as f:
        text = f.read()
    parts = re.split(r"^## ", text, flags=re.M)
    return {p.split("\n", 1)[0].strip(): p.split("\n", 1)[1].strip() for p in parts if p.strip()}


def format_chunk(chunk):
    """'[TAG] text' where TAG is the policy ID (e.g. P05) or MEMORY."""
    tag = chunk.get("source") or chunk.get("chunk_id")
    text = re.sub(r"^## P\d{2} - [^\n]*\n", "", chunk["text"].strip())  # drop the markdown heading
    return f"[{tag}] {' '.join(text.split())}"


def build_prompt(query, chunks, history=None, insufficient=False):
    """Return the full prompt string. chunks are dicts with 'text' and 'chunk_id' or 'source'
    (a policy ID or 'MEMORY'); history is a list of {'role', 'text'} turns (may be empty)."""
    s = _static_sections()
    context = INSUFFICIENT if insufficient or not chunks else "\n".join(format_chunk(c) for c in chunks)
    hist = "\n".join(f"{t['role']}: {t['text']}" for t in (history or [])) or "(none)"
    return "\n\n".join([
        f"## Goal\n{s['Goal']}",
        f"## Context\n{context}",
        f"## Constraint\n{s['Constraint']}",
        f"## Format\n{s['Format']}",
        f"## Example\n{s['Example']}",
        f"## History\n{hist}",
        f"## Question\n{query}",
    ])


def _section(prompt, name):
    m = re.search(rf"^## {name}\n(.*?)(?=^## |\Z)", prompt, flags=re.S | re.M)
    return m.group(1).strip() if m else ""


def mock_llm(prompt):
    """Deterministic stand-in for an LLM. Parses the Context section; if it is marked insufficient or empty,
    returns exactly NO_POLICY. Otherwise builds the answer only from the first context chunk: the sentences of
    that chunk that share the most words with the question (kept in their original order, at most
    MAX_WORDS words), followed by the chunk's tag in square brackets."""
    context = _section(prompt, "Context")
    if not context or context.startswith(INSUFFICIENT):
        return NO_POLICY
    first = context.split("\n")[0]
    m = re.match(r"\[([A-Z0-9]+)\]\s*(.*)", first)
    if not m:
        return NO_POLICY
    tag, body = m.group(1), m.group(2)
    q = set(re.findall(r"[a-z0-9]+", _section(prompt, "Question").lower())) - _STOP
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", body) if x.strip()]
    ranked = sorted(range(len(sents)), key=lambda i: (-len(q & set(re.findall(r"[a-z0-9]+", sents[i].lower()))), i))
    keep = sorted(ranked[:2])
    words = " ".join(sents[i] for i in keep).split()[:MAX_WORDS - 1]
    return f"{' '.join(words)} [{tag}]"


def answer_details(query, k=3, min_score=MIN_SCORE):
    """answer() with the evidence: returns dict(answer, top_score, chunks, sufficient, prompt)."""
    if not query or not query.strip():
        return {"answer": NO_POLICY, "top_score": 0.0, "chunks": [], "sufficient": False, "prompt": ""}
    chunks = retrieve(query, k=k)
    sufficient = bool(chunks) and chunks[0]["score"] >= min_score
    prompt = build_prompt(query, chunks, history=[], insufficient=not sufficient)
    return {"answer": mock_llm(prompt), "top_score": chunks[0]["score"] if chunks else 0.0,
            "chunks": chunks, "sufficient": sufficient, "prompt": prompt}


def answer(query):
    """Retrieve the top chunks, decide sufficiency with MIN_SCORE, build the prompt, call mock_llm."""
    return answer_details(query)["answer"]
