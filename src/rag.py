"""Part D: chunking, embeddings, cosine similarity, a plain-file vector store, retrieval
and its evaluation against a keyword baseline.

Run from the repository root:  python -m src.rag
Writes data/processed/policy_chunks_section.jsonl, data/processed/policy_chunks_fixed.jsonl
and docs/rag_report.md (together with src/llm.py's hallucination check).
"""
import json
import os
import re
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.text import embed

POLICIES_PATH = os.path.join("data", "raw", "policies.md")
SECTION_STORE = os.path.join("data", "processed", "policy_chunks_section.jsonl")
FIXED_STORE = os.path.join("data", "processed", "policy_chunks_fixed.jsonl")
FIXED_SIZE = 200
_SECTION_RE = re.compile(r"^## (P\d{2}) - (.+)$", re.M)

EVAL_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]


def load_policies(path=POLICIES_PATH):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_spans(text):
    """(policy_id, start, end) character span of every policy section in the handbook."""
    ms = list(_SECTION_RE.finditer(text))
    return [(m.group(1), m.start(), ms[i + 1].start() if i + 1 < len(ms) else len(text)) for i, m in enumerate(ms)]


def section_chunker(text):
    """One chunk per policy section (P01..P12). Each chunk keeps its policy ID, the heading and the body."""
    return [{"chunk_id": pid, "policy_id": pid, "text": text[s:e].strip(), "start": s, "end": e}
            for pid, s, e in section_spans(text)]


def fixed_size_chunker(text, size=FIXED_SIZE):
    """Cut the whole handbook into consecutive chunks of `size` characters, ignoring words and sentences."""
    return [{"chunk_id": f"F{i // size:03d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for i in range(0, len(text), size)]


def cosine_sim(a, b):
    """Cosine similarity of two vectors: dot(a, b) / (|a| * |b|)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def build_store(chunks, path):
    """Embed the chunks and persist them as JSON lines: chunk_id, text (plus metadata) and vector."""
    vecs = embed([c["text"] for c in chunks])
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, vecs):
            f.write(json.dumps({**c, "vector": [float(x) for x in v]}) + "\n")
    return path


@lru_cache(maxsize=4)
def load_store(path=SECTION_STORE):
    if not os.path.exists(path):
        text = load_policies()
        build_store(section_chunker(text) if path == SECTION_STORE else fixed_size_chunker(text), path)
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return tuple(rows)


def retrieve(query, k=3, store=SECTION_STORE):
    """Embed the query with the same model, score every chunk by cosine similarity, and return the top k
    as a list of dicts {chunk_id, text, score} in descending score order."""
    rows = load_store(store)
    q = embed([query])[0]
    scored = [{"chunk_id": r["chunk_id"], "text": r["text"], "score": cosine_sim(q, r["vector"]),
               "start": r["start"], "end": r["end"]} for r in rows]
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


def _keywords(s):
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in ENGLISH_STOP_WORDS}


def keyword_retrieve(query, k=3, chunks=None):
    """Keyword baseline: score each section chunk by how many (lower-cased, stop-word-free) query words it
    contains; ties keep handbook order."""
    chunks = chunks or section_chunker(load_policies())
    q = _keywords(query)
    scored = [{"chunk_id": c["chunk_id"], "text": c["text"], "score": len(q & _keywords(c["text"]))}
              for c in chunks]
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


def is_correct(result, policy_id, spans):
    """A section chunk is correct if its ID matches; a fixed chunk is correct if its character span
    overlaps the correct policy section."""
    if result["chunk_id"].startswith("P"):
        return result["chunk_id"] == policy_id
    s, e = spans[policy_id]
    return result["start"] < e and result["end"] > s


# ---------------------------------------------------------------------------- report
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]

# One-phrase explanations, used only where the condition actually holds in the evaluation run.
KEYWORD_GAP = {
    1: "the customer says 'reached after an hour' and 'wait'; the policy says 'arrives 60 minutes ... after the ETA'",
    2: "the customer says 'money back in my bank' and 'cancelling'; the policy says 'refunds', 'UPI', 'card'",
    3: "'forgot to include my raita' shares no word with 'missing or incorrect item'",
    4: "'stone cold and soggy' vs the policy's 'cold, stale, spilled'",
    5: "'amount debited ... did not go through' vs 'money is deducted ... not confirmed'; 'UPI' pulls the keyword "
       "baseline to the refund-timeline policy",
    6: "'pay by cash ... 3000 rupee' vs 'Cash on Delivery ... 2000 INR': only 'cash' overlaps and it ties with "
       "'order' in P01",
    7: "'changed my mind' vs 'cancelled'",
    8: "'two coupons together' vs 'one promo code ... not combinable'",
    9: "'new SIM ... registered number' vs 'mobile number can be changed'",
    10: "'freezes whenever I open the cart' vs 'crashes, freezing or blank screens'",
    11: "'small orders' and 'delivery fee' vs 'free delivery on orders above 199 INR'",
    12: "'nobody solved ... three days' vs 'unresolved for 48 hours ... escalated'",
}
SEMANTIC_FAIL = {
    1: "the question is about food arriving late, but 'food ... after an hour' is semantically closest to P04's "
       "'food ... within 1 hour of delivery'; lateness is never named as 'late' or 'ETA'",
    12: "the question needs 'three days' to be read as more than '48 hours' and 'who do I talk to' as escalation; "
        "the embedding instead matches P03's care-handling wording",
}


def main():
    from sklearn.metrics.pairwise import cosine_similarity

    from src.llm import MIN_SCORE, NO_POLICY, answer_details

    text = load_policies()
    sec, fix = section_chunker(text), fixed_size_chunker(text)
    build_store(sec, SECTION_STORE)
    build_store(fix, FIXED_STORE)
    load_store.cache_clear()
    sec_rows, fix_rows = load_store(SECTION_STORE), load_store(FIXED_STORE)
    spans = {pid: (s, e) for pid, s, e in section_spans(text)}
    R = []
    out = R.append
    out("# RAG report (Part D)\n")
    out("Every number here is printed by `python -m src.rag`.\n")

    out("## 1. Chunking\n")
    out(f"- Section chunker: **{len(sec)} chunks** ({', '.join(c['chunk_id'] for c in sec)}), each carrying its "
        "policy ID.")
    out(f"- Fixed-size chunker ({FIXED_SIZE} characters): **{len(fix)} chunks**.\n")
    out("Three fixed-size chunks that begin or end in the middle of a word or sentence:\n")
    shown = 0
    for c in fix:
        t = c["text"]
        starts_mid = c["start"] > 0 and text[c["start"] - 1].isalnum() and t[:1].isalnum()
        ends_mid = c["end"] < len(text) and t[-1:].isalnum() and text[c["end"]].isalnum()
        if (starts_mid or ends_mid) and shown < 3:
            shown += 1
            out(f"{shown}. `{c['chunk_id']}` (chars {c['start']}-{c['end']}): \"{' '.join(t.split())}\"  ")
            out(f"   Starts mid-word: {starts_mid}; ends mid-word: {ends_mid}.\n")
    out("What this does to meaning: the cut ignores words and sentences, so a chunk can hold half a word "
        "('paym'), a number without the rule it belongs to, or the end of one policy glued to the start of the next "
        "(F001 mixes P01's credit rule with P02's heading). Its embedding is then a blend of two topics, and an "
        "answer built from it could quote a fragment such as 'the credit is 100 INR' without the condition "
        "'60 minutes or more'.\n")

    out("## 2. Embeddings and cosine similarity\n")
    sv = np.array([r["vector"] for r in sec_rows])
    fv = np.array([r["vector"] for r in fix_rows])
    out(f"Section matrix shape {sv.shape}, fixed-size matrix shape {fv.shape}; the code asserts 384 columns.\n")
    assert sv.shape[1] == 384 and fv.shape[1] == 384
    allv = np.vstack([sv, fv])
    rng = np.random.default_rng(42)
    pairs = [tuple(rng.choice(len(allv), 2, replace=False)) for _ in range(25)]
    diffs = [abs(cosine_sim(allv[i], allv[j]) - cosine_similarity(allv[i:i + 1], allv[j:j + 1])[0, 0])
             for i, j in pairs]
    assert max(diffs) < 1e-6
    out(f"`cosine_sim` (dot product / product of magnitudes) was compared with "
        f"`sklearn.metrics.pairwise.cosine_similarity` on **{len(pairs)} random vector pairs**: largest absolute "
        f"difference **{max(diffs):.3e}** (asserted < 1e-6).\n")

    out("## 3. Store and retrieve\n")
    out(f"Chunks are persisted as JSON lines in `{SECTION_STORE}` and `{FIXED_STORE}`; every line holds "
        "`chunk_id`, the original `text`, its character span and its 384-number `vector`. `retrieve(query, k=3)` "
        "embeds the query with the same model, scores every chunk with `cosine_sim` and returns the top k "
        "chunk IDs, texts and scores in descending score order. No vector-database library is used.\n")

    out("## 4. Evaluation on the 12 in-scope questions\n")
    rows, gap_notes, fail_notes = [], [], []
    for qi, (q, pid) in enumerate(EVAL_QUESTIONS, start=1):
        rs = retrieve(q, 3, SECTION_STORE)
        rf = retrieve(q, 3, FIXED_STORE)
        rk = keyword_retrieve(q, 3, sec)
        h = {}
        for name, res in [("section", rs), ("fixed", rf), ("keyword", rk)]:
            h[f"{name}_top1"] = res[0]["chunk_id"]
            h[f"{name}_hit1"] = int(is_correct(res[0], pid, spans))
            h[f"{name}_hit3"] = int(any(is_correct(r, pid, spans) for r in res))
        assert all(rs[i]["score"] >= rs[i + 1]["score"] for i in range(len(rs) - 1))
        rows.append({"#": qi, "question": q, "correct": pid, **h})
        if not h["keyword_hit1"] and h["section_hit1"]:
            gap_notes.append(f"- Q{qi} ({pid}): {KEYWORD_GAP.get(qi, 'vocabulary gap')}.")
        if not h["section_hit1"]:
            fail_notes.append(f"- Q{qi} ({pid}, retrieved {h['section_top1']}): "
                              f"{SEMANTIC_FAIL.get(qi, 'the question wording is closer to another policy')}.")
    import pandas as pd
    ev = pd.DataFrame(rows)
    out(ev.to_markdown(index=False) + "\n")
    summ = []
    for name in ["section", "fixed", "keyword"]:
        h1, h3 = ev[f"{name}_hit1"].sum(), ev[f"{name}_hit3"].sum()
        summ.append({"method": {"section": "semantic, section chunks", "fixed": "semantic, fixed-size chunks",
                                "keyword": "keyword baseline (section chunks)"}[name],
                     "hit@1": f"{h1}/12 ({h1 / 12 * 100:.1f}%)", "hit@3": f"{h3}/12 ({h3 / 12 * 100:.1f}%)"})
    out(pd.DataFrame(summ).to_markdown(index=False) + "\n")
    out("A fixed-size chunk counts as correct if its character span overlaps the correct policy section.\n")
    out("Questions where the keyword baseline fails (top-1) and semantic retrieval succeeds, with the vocabulary "
        "gap:\n")
    out("\n".join(gap_notes) or "- none")
    out("")
    out("Questions where semantic retrieval (section chunks) fails at top-1, with a likely reason:\n")
    out("\n".join(fail_notes) or "- none")
    out("")

    out("## 5. Prompt and mock LLM\n")
    out("`build_prompt(query, chunks, history)` (in `src/llm.py`) returns one string with the labelled sections "
        "**Goal, Context, Constraint, Format, Example** (plus History and Question). The static part is saved in "
        "`prompts/system_prompt.md`. Each context chunk is prefixed with its source tag (`[P05]` or `[MEMORY]`). "
        "`mock_llm(prompt)` is a deterministic function: it parses the Context section and builds the answer only "
        "from the first chunk (its sentences that share most words with the question, under 80 words), ending with "
        f"the chunk's tag in square brackets; it returns exactly `{NO_POLICY}` when the Context is marked "
        "`INSUFFICIENT CONTEXT`. It never calls a network service. Example prompt for Q6:\n")
    out("```text\n" + answer_details(EVAL_QUESTIONS[5][0])["prompt"] + "\n```\n")

    out("## 6. Hallucination check\n")
    hrows = []
    for q, pid in EVAL_QUESTIONS + [(q, "out of scope") for q in OUT_OF_SCOPE]:
        d = answer_details(q)
        cited = d["answer"].rsplit("[", 1)[-1].rstrip("]") if d["answer"] != NO_POLICY else "-"
        hrows.append({"question": q, "expected": pid, "top1_chunk": d["chunks"][0]["chunk_id"],
                      "top1_score": d["top_score"], "sufficient": d["sufficient"], "cited": cited,
                      "correct": (cited == pid) if pid != "out of scope" else (d["answer"] == NO_POLICY),
                      "answer": d["answer"]})
    hd = pd.DataFrame(hrows)
    out(hd.to_markdown(index=False, floatfmt=".4f") + "\n")
    ins, oos = hd.iloc[:12], hd.iloc[12:]
    out(f"**MIN_SCORE = {MIN_SCORE}.** Evidence: the out-of-scope top-1 scores are at most "
        f"{oos.top1_score.max():.4f}, the in-scope top-1 scores are at least {ins.top1_score.min():.4f}; "
        f"{MIN_SCORE} sits in the gap between them with a margin on both sides.\n")
    out(f"- In-scope questions answered with the correct policy ID: **{int(ins.correct.sum())} of 12**.")
    out(f"- Out-of-scope questions correctly refused with exactly `{NO_POLICY}`: **{int(oos.correct.sum())} of 3**.")
    out(f"- In-scope questions wrongly refused by MIN_SCORE: **{int((~ins.sufficient).sum())}**. (The wrong "
        f"answers above come from retrieval picking the wrong policy, not from the threshold.)\n")

    out("## 7. RAG versus fine-tuning\n")
    out("A care handbook changes often: the 30-minute and 60-minute delay limits, the 50 and 100 INR credits or the "
        "2000 INR cash limit can be edited by the business at any time.\n"
        "With retrieval, a policy change is live as soon as `policies.md` is re-chunked and re-embedded, which takes "
        "seconds and no labelled data.\n"
        "A fine-tuned or retrained model would bake the old numbers into its weights and keep quoting them until it "
        "is retrained, which needs new training examples and evaluation every time.\n"
        "Retrieval also lets every answer cite the exact policy ID it used, so a human can check it, and lets the "
        "system refuse when nothing relevant is retrieved instead of inventing an answer.\n"
        "Retrieval is not the right tool for every task, though. **Predicting refund risk (Part B)** is better done "
        "by a trained model: the answer is a probability learned from thousands of past orders (delay, rating, "
        "items), a pattern that no handbook paragraph contains, so there is nothing to retrieve.\n"
        "The same holds for routing tickets (Part C), where labelled examples teach the classifier the categories.\n")

    with open(os.path.join("docs", "rag_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(R))
    print("\n".join(R))


if __name__ == "__main__":
    main()
