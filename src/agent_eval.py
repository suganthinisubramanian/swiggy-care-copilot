"""Part E: run the scripted 12-turn session and the 8 scenarios, and write docs/agent_report.md.

Run from the repository root:  python -m src.agent_eval
"""
import json
import os

import pandas as pd

from src import agent
from src.agent import run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory

SCRIPT = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, policy P01"),
    ("Order ORD000047 arrived late", "delay 58, INR 50, policy P01"),
    ("ORD000009 reached after a long wait", "delay 30, INR 50, policy P01"),
    ("ORD000001 was a bit late", "delay 29, INR 0"),
    ("ORD000002 was fine, just checking the status", "delay 8, INR 0"),
    ("ORD999999 never reached me", "order not found: only get_order_details called, then a polite refusal"),
    ("Where is ORD00026?", "malformed ID rejected, no tool called at all"),
    ("How long does a card refund take?", "no order ID, search_policy used, policy P02 cited"),
]
EXPECT = [(104, 100), (58, 50), (30, 50), (29, 0), (8, 0)]

RULES = """| Rule | Condition (checked in this order) | Tools called |
|:-----|:----------------------------------|:-------------|
| R1 | message is empty or whitespace only | none, polite refusal |
| R2 | an order-like ID (`ORD` + digits) is present but is not `ORD` + exactly six digits | none, polite refusal |
| R3 | a well-formed order ID is in the message (any ticket class) | `get_order_details` then `check_delay_compensation`; also `predict_refund_risk` if the message mentions a refund or risk. If `get_order_details` returns not-found, stop and refuse politely with no other tool |
| R4 | no ID in the message, the message concerns lateness or compensation (late, delay, wait, compensation, credit, ETA) and an order ID is remembered | same as R3 on the remembered ID |
| R5 | memory question (remind me, what is my name, what did I ask, earlier) | none; key facts (or the vector-recalled turn) become the first Context chunk, tagged `[MEMORY]` |
| R6 | greeting (hi / hello / hey) without a question | none, greet by remembered name |
| R7 | anything else: a policy question, or a complaint without an order ID | `search_policy` (top-3 chunks; below `MIN_SCORE` the context is marked insufficient) |
"""


def main():
    R = []
    out = R.append
    out("# Agent report (Part E)\n")
    out("Every transcript and table here is produced by `python -m src.agent_eval` (deterministic: the mock LLM "
        "and all models are fixed).\n")
    out("## 1. Tools (`src/tools.py`)\n")
    out("- `get_order_details(order_id)` reads `data/processed/orders_clean.csv`; returns ID, city, payment mode, "
        "promised and actual minutes, `delay_min`, order value and membership level, or `{\"error\": ...}` for a "
        "malformed (not `ORD` + six digits) or unknown ID.")
    out("- `check_delay_compensation(order_id)` applies P01 exactly: delay >= 60 min -> INR 100, >= 30 -> INR 50, "
        "otherwise INR 0; returns the delay, the amount and `policy_id: P01`.")
    out("- `predict_refund_risk(order_id)` builds the features with the Part A functions, loads "
        "`models/model_v2.pkl` and returns the probability and whether it is at or above `RISK_THRESHOLD`.")
    out("- `search_policy(query)` calls the Part D `retrieve` and returns the top-3 chunks.\n")
    out("## 2. Agent loop and rule table (`src/agent.py`)\n")
    out("**Perceive** builds `{text, order_id (regex), category, confidence}` with `classify_ticket`. **Reason** "
        "validates first, then picks tools with this explicit rule table. The ticket class is recorded in the "
        "input for routing, but it never overrides the rules: a well-formed order ID triggers the order tools "
        "whatever the class. **Act** calls the chosen tools. **Observe** puts the tool results "
        "into the Context section of `build_prompt` and calls `mock_llm`. Every `trace` entry has the keys "
        "`thought`, `action`, `action_input`, `observation`.\n")
    out(RULES)
    out("The prompt always contains the key facts, the buffer view (`history_for_prompt()`) and the recalled "
        "turns: for memory questions they are the first Context chunk, otherwise they follow the tool or policy "
        "chunks, tagged `[MEMORY]`.\n")

    out("## 3. Validation behaviour\n")
    for msg in ["Where is ORD00026?", "   ", "ORD999999 never reached me"]:
        r = run_agent(msg, Memory())
        out(f"- Message `{msg!r}` -> tools called: `{r['tools_called']}` -> \"{r['answer']}\"")
        out(f"  - trace: `{json.dumps(r['trace'], default=str)}`")
    out("")

    out(f"## 4. Memory (`src/memory.py`)\n")
    out(f"`Memory` holds a conversation **buffer** (every turn, keys `role` user/AI and `text`), **key facts** "
        "(name from \"I am\" / \"My name is\", city from \"from\", last order ID; always read with `.get()`) and a "
        "**vector memory** (each user turn embedded with all-MiniLM-L6-v2 and stored with its turn number; "
        f"`recall(query, k=2)` returns the most similar past turns). Context-window guard: "
        f"`MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}` (tokens = whitespace-separated words); "
        "`history_for_prompt()` returns the most recent turns that fit. Older turns leave the view only, never the "
        "buffer, the vector memory or the key facts.\n")

    out("## 5. Scripted 12-turn session (one session)\n")
    mem = Memory()
    rows = []
    for i, msg in enumerate(SCRIPT, start=1):
        r = run_agent(msg, mem)
        rec = "; ".join(f"turn {x['turn']} ({x['score']:.3f})" for x in r["recalled"]) or "-"
        rows.append({"turn": i, "user": msg, "answer": r["answer"], "tools_called": ", ".join(r["tools_called"])
                     or "none", "buffer_view_tokens": r["view_tokens"],
                     "older_turns_dropped_from_view": f"yes ({r['dropped_turns']} entries)" if r["dropped_turns"]
                     else "no", "recalled_turns (similarity)": rec})
        if i == 11:
            facts_at_11 = r["facts"]
            dropped_11 = r["dropped_turns"]
        if i == 12:
            recall_12 = r["recalled"][0]
    out(pd.DataFrame(rows).to_markdown(index=False) + "\n")
    out(f"- **Turn 3** has no order ID; rule R4 uses the remembered order `{facts_at_11.get('last_order_id')}` "
        "because the message is about compensation.")
    out(f"- **Turn 11** is answered from the **key facts** `{facts_at_11}` while {dropped_11} older buffer entries "
        "(including turn 2 with the order ID and turn 1 with the name) are already outside the buffer view.")
    out(f"- **Turn 12** is answered by **vector-memory recall of turn {recall_12['turn']}** "
        f"(\"{recall_12['text']}\", similarity **{recall_12['score']:.3f}**); the memory component that supplied "
        "it is the vector memory, and the earlier answer is read from the full buffer.\n")

    out("## 6. Scenario evaluation (fresh session each)\n")
    srows = []
    for i, (msg, exp) in enumerate(SCENARIOS, start=1):
        r = run_agent(msg, Memory())
        comp = next((t["observation"] for t in r["trace"] if t["action"] == "check_delay_compensation"), None)
        if i <= 5:
            ok = comp is not None and (comp["delay_min"], comp["compensation_inr"]) == EXPECT[i - 1] and \
                comp["policy_id"] == "P01"
        elif i == 6:
            ok = r["tools_called"] == ["get_order_details"] and "couldn't find" in r["answer"]
        elif i == 7:
            ok = r["tools_called"] == [] and "valid order ID" in r["answer"]
        else:
            ok = r["tools_called"] == ["search_policy"] and r["answer"].endswith("[P02]")
        srows.append({"#": i, "message": msg, "expected": exp, "tools_called": ", ".join(r["tools_called"]) or "none",
                      "delay_min": comp["delay_min"] if comp else "-",
                      "compensation_inr": comp["compensation_inr"] if comp else "-",
                      "answer": r["answer"], "matches_expected": "yes" if ok else "NO"})
    sdf = pd.DataFrame(srows)
    out(sdf.to_markdown(index=False) + "\n")
    out(f"**{(sdf.matches_expected == 'yes').sum()} of 8** scenarios match the expected result.\n")

    out("## 7. Single agent or several\n")
    out("I built a single agent because every turn needs at most two cheap, deterministic tool calls chosen by a "
        "small rule table, and all tools share one memory and one prompt builder.\n"
        "One loop keeps the trace easy to read and audit: each answer has one chain of Thought, Action, "
        "Observation.\n"
        "Splitting would add hand-offs, latency and places where context (the remembered order ID, the "
        "customer's name) can be lost, without improving any answer here.\n"
        "I would split it when the work grows: many more tools, real refunds that need approval, or different "
        "teams owning different parts.\n"
        "Then I would use three agents: a **Router** (classifies the message, validates IDs and owns the "
        "Memory), an **Order agent** (order lookup, P01 compensation, refund-risk scoring) and a **Policy agent** "
        "(retrieval and grounded answers).\n"
        "The Router would hand each specialist the cleaned message, the validated order ID and the key facts; the "
        "specialist would hand back its answer, its cited policy ID and its trace, and the Router would write the "
        "turn to memory.\n"
        "High-risk actions (P12: orders flagged high refund risk) would go to a human reviewer, not to another "
        "agent.\n")

    with open(os.path.join("docs", "agent_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(R))
    print("\n".join(R))


if __name__ == "__main__":
    main()
