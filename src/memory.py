"""Part E: conversation memory with a buffer, key facts and a vector memory."""
import re

from src.rag import cosine_sim
from src.text import embed

MAX_CONTEXT_TOKENS = 150  # tokens approximated as whitespace-separated words
_NAME_RE = re.compile(r"\b(?:I am|I'm|My name is|my name is)\s+([A-Z][a-z]+)")
_CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-z]+)")
_ORDER_RE = re.compile(r"\bORD\d{6}\b")


def n_tokens(text):
    return len(str(text).split())


class Memory:
    """Three kinds of memory for one conversation.

    - buffer: list of {"role": "user" | "AI", "text": ...}, holding every turn (never deleted)
    - facts: dict with the customer's name, city and last order ID; read with .get() so a missing fact is None
    - vectors: every user turn embedded with all-MiniLM-L6-v2 and stored with its turn number
    """

    def __init__(self):
        self.buffer = []
        self.facts = {}
        self.vectors = []  # list of (turn_number, text, vector)
        self.user_turns = 0

    # -------------------------------------------------------------- writing
    def update_facts(self, text):
        m = _NAME_RE.search(text)
        if m:
            self.facts["name"] = m.group(1)
        m = _CITY_RE.search(text)
        if m:
            self.facts["city"] = m.group(1)
        ids = _ORDER_RE.findall(text)
        if ids:
            self.facts["last_order_id"] = ids[-1]

    def add_user_turn(self, text):
        """Store a user turn in the buffer, the key facts and the vector memory; returns its turn number."""
        self.user_turns += 1
        self.buffer.append({"role": "user", "text": text, "turn": self.user_turns})
        self.update_facts(text)
        if text.strip():
            self.vectors.append((self.user_turns, text, embed([text])[0]))
        return self.user_turns

    def add_ai_turn(self, text):
        self.buffer.append({"role": "AI", "text": text, "turn": self.user_turns})

    # -------------------------------------------------------------- reading
    def get(self, key, default=None):
        return self.facts.get(key, default)

    def recall(self, query, k=2, exclude_turn=None):
        """The k most similar past user turns by cosine similarity: [{turn, text, score}], best first."""
        q = embed([query])[0]
        scored = [{"turn": t, "text": txt, "score": cosine_sim(q, v)}
                  for t, txt, v in self.vectors if t != exclude_turn]
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:k]

    def answer_for_turn(self, turn):
        """The AI reply given to a user turn (from the full buffer, which is never truncated)."""
        for t in self.buffer:
            if t["role"] == "AI" and t["turn"] == turn:
                return t["text"]
        return None

    def history_for_prompt(self):
        """The most recent turns that fit within MAX_CONTEXT_TOKENS (older turns are dropped from this view
        only, never from the buffer, the vector memory or the key facts)."""
        view, used = [], 0
        for t in reversed(self.buffer):
            n = n_tokens(t["text"])
            if used + n > MAX_CONTEXT_TOKENS:
                break
            view.append(t)
            used += n
        return list(reversed(view))

    def buffer_stats(self):
        view = self.history_for_prompt()
        return {"buffer_turns": len(self.buffer), "view_turns": len(view),
                "view_tokens": sum(n_tokens(t["text"]) for t in view),
                "dropped_turns": len(self.buffer) - len(view)}

    def facts_text(self):
        parts = []
        if self.get("name"):
            parts.append(f"Your name is {self.get('name')}.")
        if self.get("last_order_id"):
            parts.append(f"The order you complained about is {self.get('last_order_id')}.")
        if self.get("city"):
            parts.append(f"You are from {self.get('city')}.")
        return " ".join(parts)

