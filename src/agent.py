"""Part E: the care agent loop (Perceive -> Reason -> Act -> Observe).

run_agent(message, session) returns {"answer": ..., "trace": [...], ...}. `session` is a Memory object or a
session_id string (one Memory per session_id is kept in SESSIONS).

Rule table used in Reason (also documented in docs/agent_report.md):
  R1 empty / whitespace-only message           -> refuse politely, no tool
  R2 order-like ID that is malformed (ORD + not exactly 6 digits) -> refuse politely, no tool
  R3 well-formed order ID in the message, any class -> get_order_details, then check_delay_compensation
     (if get_order_details returns not-found: stop, no other tool, polite refusal)
     + predict_refund_risk when the message mentions a refund or risk
  R4 no ID, but the message concerns lateness or compensation and an order ID is remembered
     -> same tools as R3 on the remembered ID
  R5 memory question (remind me / my name / what did I ask earlier) -> no tool; answer from key facts
     (or from the recalled turn for 'what did I ask earlier'), tagged [MEMORY]
  R6 greeting with nothing else to answer      -> no tool, greet by name
  R7 anything else (a policy question or a complaint without an order) -> search_policy
"""
import re

from src.llm import MIN_SCORE, NO_POLICY, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (check_delay_compensation, get_order_details, is_valid_order_id, predict_refund_risk,
                       search_policy)

SESSIONS = {}
_ANY_ORDER_RE = re.compile(r"\bORD\d+\b", re.I)
_LATE_STRONG = re.compile(r"\b(late|delay\w*|compensat\w*|wait\w*|credit|eta)\b", re.I)
_REFUND_WORDS = re.compile(r"\b(refund\w*|risk\w*)\b", re.I)
_MEMORY_Q = re.compile(r"\b(remind me|what is my name|what's my name|did i ask|what did i|earlier)\b", re.I)
_RECALL_Q = re.compile(r"\b(did i ask|what did i|earlier)\b", re.I)
_GREETING = re.compile(r"^\s*(hi|hello|hey|good (morning|evening|afternoon))\b", re.I)

REFUSE_EMPTY = "I'm sorry, I didn't receive a message. Could you tell me how I can help with your order?"
REFUSE_MALFORMED = ("I'm sorry, '{oid}' doesn't look like a valid order ID. Order IDs are ORD followed by exactly "
                    "six digits, for example ORD000123. Could you check and send it again?")
REFUSE_NOT_FOUND = ("I'm sorry, I couldn't find order {oid} in our records. Please check the order ID in the app "
                    "under My Orders and send it again.")


def get_session(session_id):
    """One Memory per session_id."""
    if session_id not in SESSIONS:
        SESSIONS[session_id] = Memory()
    return SESSIONS[session_id]


def perceive(message):
    """Input dictionary: raw text, any order ID found by a regular expression, and the ticket category."""
    text = message if isinstance(message, str) else ""
    m = _ANY_ORDER_RE.search(text)
    category, conf = classify_ticket(text) if text.strip() else (None, 0.0)
    return {"text": text, "order_id": m.group(0).upper() if m else None, "category": category,
            "confidence": round(conf, 4)}


def _compensation_chunk(res):
    if res["compensation_inr"] > 0:
        second = (f"Under policy P01 you receive a {res['compensation_inr']} INR wallet credit, added automatically "
                  "within 24 hours.")
    else:
        second = "Under policy P01 no compensation applies, because the delay is under 30 minutes."
    return {"source": "P01",
            "text": f"Order {res['order_id']} was promised in {res['promised_eta_min']} minutes and delivered in "
                    f"{res['actual_delivery_min']} minutes, a delay of {res['delay_min']} minutes. {second}"}


def run_agent(message, session):
    """Run Perceive, Reason, Act, Observe for one user message and return {answer, trace, tools_called, ...}."""
    mem = session if isinstance(session, Memory) else get_session(session)
    trace, tools_called, chunks = [], [], []

    # ------------------------------------------------------------ Perceive
    inp = perceive(message)
    text = inp["text"]
    remembered = mem.get("last_order_id")
    turn = mem.add_user_turn(text)
    recalled = mem.recall(text, k=2, exclude_turn=turn) if text.strip() else []

    def call(tool, arg, thought):
        obs = tool(arg)
        trace.append({"thought": thought, "action": tool.__name__, "action_input": arg, "observation": obs})
        tools_called.append(tool.__name__)
        return obs

    def finish(answer, thought=None, action="respond", sufficient=True):
        if thought:
            trace.append({"thought": thought, "action": action, "action_input": None, "observation": None})
        mem.add_ai_turn(answer)
        return {"answer": answer, "trace": trace, "tools_called": tools_called, "input": inp,
                "recalled": recalled, "facts": dict(mem.facts), **mem.buffer_stats()}

    # ------------------------------------------------------------ Reason (validation first)
    if not text.strip():
        return finish(REFUSE_EMPTY, "R1: the message is empty, so I refuse politely without calling a tool.",
                      "refuse")
    if inp["order_id"] and not is_valid_order_id(inp["order_id"]):
        return finish(REFUSE_MALFORMED.format(oid=inp["order_id"]),
                      f"R2: {inp['order_id']} is malformed (needs ORD + exactly six digits), so I refuse without "
                      "calling a tool.", "refuse")

    order_id, rule = None, None
    if inp["order_id"]:
        order_id, rule = inp["order_id"], "R3"
    elif remembered and _LATE_STRONG.search(text) and not _MEMORY_Q.search(text):
        order_id, rule = remembered, "R4"

    # ------------------------------------------------------------ Act + Observe
    if order_id:
        why = ("a well-formed order ID is in the message" if rule == "R3" else
               f"the message is about lateness/compensation and I remember order {order_id}")
        d = call(get_order_details, order_id, f"{rule}: {why}, so I look the order up first.")
        if "error" in d:
            return finish(REFUSE_NOT_FOUND.format(oid=order_id),
                          "The order was not found, so I stop here and refuse politely without other tools.",
                          "refuse")
        comp = call(check_delay_compensation, order_id,
                    f"{rule}: apply policy P01 to the order's delay to work out the compensation.")
        chunks.append(_compensation_chunk(comp))
        if _REFUND_WORDS.search(text):
            call(predict_refund_risk, order_id, "The customer mentions a refund, so I also score refund risk.")
    elif _MEMORY_Q.search(text):
        if _RECALL_Q.search(text) and recalled:
            best = recalled[0]
            prev = (mem.answer_for_turn(best["turn"]) or "").rsplit(" [", 1)[0]
            chunks.append({"source": "MEMORY",
                           "text": f"Earlier, in turn {best['turn']}, you asked: \"{best['text']}\" "
                                   f"(similarity {best['score']:.3f}). I answered: {prev}"})
            trace.append({"thought": f"R5: memory question; vector recall returns turn {best['turn']} "
                                     f"(similarity {best['score']:.3f}).",
                          "action": "recall_memory", "action_input": text, "observation": recalled})
        else:
            chunks.append({"source": "MEMORY", "text": mem.facts_text() or "I do not have that detail yet."})
            trace.append({"thought": "R5: memory question; answer from the key facts.",
                          "action": "read_key_facts", "action_input": None, "observation": dict(mem.facts)})
    elif _GREETING.search(text) and "?" not in text:
        name = mem.get("name")
        return finish(f"Hello{' ' + name if name else ''}! I'm the Swiggy Care Copilot. How can I help with your "
                      "order today?", "R6: a greeting with no question, so no tool is needed.")
    else:
        res = call(search_policy, text, "R7: a policy question (or a complaint without an order), so I search the "
                                        "care policy handbook.")
        top = res["results"][0]["score"] if res["results"] else 0.0
        if top < MIN_SCORE:
            prompt = build_prompt(text, [], mem.history_for_prompt(), insufficient=True)
            return finish(mock_llm(prompt), f"Top policy score {top:.3f} < MIN_SCORE {MIN_SCORE}: insufficient.")
        chunks.extend({"source": r["chunk_id"], "text": r["text"]} for r in res["results"])

    # key facts and recalled turns are always in the prompt (after the main context unless it is a memory question)
    if not _MEMORY_Q.search(text):
        if mem.facts_text():
            chunks.append({"source": "MEMORY", "text": mem.facts_text()})
        for r in recalled:
            chunks.append({"source": "MEMORY", "text": f"Turn {r['turn']}: {r['text']}"})
    prompt = build_prompt(text, chunks, mem.history_for_prompt())
    answer = mock_llm(prompt)
    out = finish(answer)
    out["prompt"] = prompt
    return out
