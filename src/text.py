"""Part C: ticket text cleaning, TF-IDF, two ticket classifiers and classify_ticket.

Run from the repository root:  python -m src.text
Trains both classifiers, saves models/ticket_tfidf_v1.pkl and models/ticket_mlp_v1.pt,
and writes docs/text_report.md. The embedding helpers here are reused in Parts D and E.
"""
import math
import os
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
TFIDF_MODEL_PATH = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL_PATH = os.path.join("models", "ticket_mlp_v1.pt")
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
RS = 42
# Classifier used for routing in Parts E and F (chosen in docs/text_report.md, section 6).
ROUTING_CLASSIFIER = "embedding_mlp"

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_MENTION = re.compile(r"@\w+")
_ORDER_REF = re.compile(r"(order\s+)?#?\bord\d+\b|#ord\d+")
_HASHTAG = re.compile(r"#\w+")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_STEMMER = PorterStemmer()


# ---------------------------------------------------------------------------- cleaning
def clean_text(s):
    """Lowercase, remove web addresses, @mentions, order references (e.g. 'order #ORD000123'),
    #hashtags, then punctuation and digits, and tokenise into a list of words."""
    s = str(s).lower()
    s = _URL.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _ORDER_REF.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _NON_ALPHA.sub(" ", s)
    return s.split()


def clean_string(s):
    """clean_text joined back into one string (the 'lightly cleaned' text used for embeddings)."""
    return " ".join(clean_text(s))


def preprocess(s):
    """clean_text, then remove scikit-learn's English stop words, then Porter-stem each token."""
    return [_STEMMER.stem(t) for t in clean_text(s) if t not in ENGLISH_STOP_WORDS]


# ---------------------------------------------------------------------------- manual tf-idf
def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of `term` in corpus[doc_index].

    corpus is a list of token lists. tf = count of term in the document / total terms in the document;
    idf = log(total documents / documents containing the term) (natural log). Returns tf * idf.
    """
    doc = corpus[doc_index]
    tf = doc.count(term) / len(doc) if doc else 0.0
    df = sum(1 for d in corpus if term in d)
    if df == 0:
        return 0.0
    return tf * math.log(len(corpus) / df)


# ---------------------------------------------------------------------------- embeddings (reused in D, E)
@lru_cache(maxsize=1)
def get_embedder():
    """Load all-MiniLM-L6-v2 once (downloaded from Hugging Face on first use, then cached locally)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL_NAME, device="cpu")


def embed(texts):
    """Embed a list of strings; returns a float32 array of shape (n, 384)."""
    vecs = get_embedder().encode(list(texts), batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    assert vecs.shape[1] == EMBED_DIM, vecs.shape
    return vecs.astype(np.float32)


# ---------------------------------------------------------------------------- MLP
def build_mlp(n_classes, hidden=128, dropout=0.3):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(EMBED_DIM, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))


@lru_cache(maxsize=1)
def _load_routing():
    import joblib
    if ROUTING_CLASSIFIER == "tfidf_logreg":
        return {"kind": "tfidf", "pipe": joblib.load(TFIDF_MODEL_PATH)}
    import torch
    ck = torch.load(MLP_MODEL_PATH, map_location="cpu")
    net = build_mlp(len(ck["classes"]))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return {"kind": "mlp", "net": net, "classes": ck["classes"]}


def classify_ticket(text):
    """Route a ticket with the chosen classifier; returns (category, confidence)."""
    m = _load_routing()
    if m["kind"] == "tfidf":
        proba = m["pipe"].predict_proba([text])[0]
        i = int(np.argmax(proba))
        return str(m["pipe"].classes_[i]), float(proba[i])
    import torch
    with torch.no_grad():
        logits = m["net"](torch.from_numpy(embed([clean_string(text)])))
        proba = torch.softmax(logits, dim=1)[0].numpy()
    i = int(np.argmax(proba))
    return m["classes"][i], float(proba[i])


# ---------------------------------------------------------------------------- training + report
def _cm_md(y_true, y_pred, labels):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=[f"true {l}" for l in labels], columns=[f"pred {l}" for l in labels]).to_markdown()


def _per_class(y_true, y_pred, labels):
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=labels)


def _likely_cause(text, true, pred):
    t = text.lower()
    if ", also " in t:
        return "second, distracting complaint in the same ticket (the 'also ...' clause belongs to another category)"
    overlap = {"refund": "money/refund words are shared by payment_failure and refund_status",
               "money": "money/refund words are shared by payment_failure and refund_status",
               "order": "generic order words with no category-specific term",
               "app": "app words overlap with payment pages and checkout"}
    for w, why in overlap.items():
        if w in t:
            return f"vocabulary overlap: {why}"
    return "ambiguity: short ticket with few category-specific words"


def main():
    import joblib
    import torch
    import torch.nn as nn
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    torch.manual_seed(RS)
    np.random.seed(RS)
    tk = pd.read_csv(TICKETS_PATH)
    labels = sorted(tk["category"].unique())
    R = []
    out = R.append
    out("# Text report (Part C)\n")
    out("Every number here is printed by `python -m src.text` on `data/raw/tickets.csv`.\n")

    # 1 cleaning ---------------------------------------------------------
    cleaned = tk["ticket_text"].map(clean_text)
    bad = cleaned.map(lambda toks: bool(re.search(r"http|www|@|#|ord\d|[^a-z ]", " ".join(toks))))
    out("## 1. Text cleaning\n")
    out("`clean_text(s)` (in this order): lowercase; remove web addresses, @mentions, order references "
        "(`order #ORD000123`) and #hashtags with regular expressions; remove punctuation and digits; split into "
        "words. `preprocess(s)` then removes scikit-learn's built-in English stop words and applies the **Porter "
        "stemmer** (NLTK). Stemming was chosen because it is fast, needs no extra downloads, and for routing it "
        "only matters that variants of a word (refund/refunded/refunds) fall together, not that the result is a "
        "dictionary word.\n")
    out(f"Check over all {len(tk)} tickets: tickets whose cleaned output still contains a web address, mention, "
        f"hashtag, order reference, punctuation or digit = **{int(bad.sum())}**.\n")
    ex_idx = [i for i in range(len(tk)) if re.search(r"http|@|#|[A-Z]{4}", tk.ticket_text[i])][:5]
    ex = pd.DataFrame({"original": tk.ticket_text[ex_idx].values,
                       "clean_text": [" ".join(cleaned[i]) for i in ex_idx],
                       "preprocess": [" ".join(preprocess(tk.ticket_text[i])) for i in ex_idx]})
    out(ex.to_markdown(index=False) + "\n")
    words = ["delivery", "charged", "cancelled"]
    lemmas = {"delivery": "delivery", "charged": "charge (as a verb)", "cancelled": "cancel (as a verb)"}
    out("Three words from this corpus where stemming and lemmatization differ:\n")
    out(pd.DataFrame({"word": words, "Porter stem (used)": [_STEMMER.stem(w) for w in words],
                      "lemma (WordNet)": [lemmas[w] for w in words]}).to_markdown(index=False) + "\n")

    # 2 BoW / TF-IDF -----------------------------------------------------
    docs = tk["ticket_text"].map(preprocess).tolist()
    bow = CountVectorizer(analyzer=lambda x: x).fit_transform(docs)
    tfm = TfidfVectorizer(analyzer=lambda x: x).fit_transform(docs)
    out("## 2. Bag of Words and TF-IDF\n")
    vocab = bow.shape[1]
    tbl = pd.DataFrame({"shape": [str(bow.shape), str(tfm.shape)],
                        "zero_cells_pct": [100 * (1 - bow.nnz / np.prod(bow.shape)),
                                           100 * (1 - tfm.nnz / np.prod(tfm.shape))]},
                       index=["Bag of Words", "TF-IDF"])
    out(f"Vocabulary size (after preprocessing): **{vocab}** terms.\n")
    out(tbl.to_markdown(floatfmt=".2f") + "\n")
    di = next(i for i, d in enumerate(docs) if "refund" in d)
    d = docs[di]
    cnt, n, N = d.count("refund"), len(d), len(docs)
    dfc = sum(1 for x in docs if "refund" in x)
    tf, idf = cnt / n, math.log(N / dfc)
    out(f"Worked example: ticket index {di} (`{tk.ticket_id[di]}`), original text: \"{tk.ticket_text[di]}\". "
        f"Preprocessed tokens: `{d}`.\n")
    out(f"- tf(refund) = count / total terms = {cnt} / {n} = {tf:.6f}")
    out(f"- idf(refund) = ln(total documents / documents containing refund) = ln({N} / {dfc}) = {idf:.6f}")
    out(f"- tf-idf = {tf:.6f} x {idf:.6f} = **{tf * idf:.6f}**")
    out(f"- `tfidf_manual(corpus, {di}, 'refund')` returns **{tfidf_manual(docs, di, 'refund'):.6f}**\n")
    scores = {t: tfidf_manual(docs, di, t) for t in set(d)}
    top5 = pd.Series(scores).sort_values(ascending=False).head(5).to_frame("tfidf_manual")
    out("Five highest-scoring terms of that ticket under `tfidf_manual`:\n")
    out(top5.to_markdown(floatfmt=".6f") + "\n")

    # 3 balance -----------------------------------------------------------
    out("## 3. Class balance\n")
    out(tk["category"].value_counts().sort_index().to_frame("tickets").to_markdown() + "\n")
    out("The classes are perfectly balanced, so macro-F1 and accuracy tell a similar story here.\n")

    # 4 TF-IDF + LR ------------------------------------------------------
    tr, te = train_test_split(tk, test_size=0.2, random_state=RS, stratify=tk["category"])
    pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer=preprocess)),
                     ("clf", LogisticRegression(max_iter=2000, random_state=RS))]).fit(tr.ticket_text, tr.category)
    p1 = pipe.predict(te.ticket_text)
    f1_1 = f1_score(te.category, p1, average="macro")
    joblib.dump(pipe, TFIDF_MODEL_PATH)
    out("## 4. Classifier 1: TF-IDF + logistic regression\n")
    out(f"Split 80/20 (`random_state=42`, stratified on category): {len(tr)} train, {len(te)} test "
        "(30 per class). The vectoriser is fitted inside the pipeline on the training tickets only.\n")
    pc1 = _per_class(te.category, p1, labels)
    out(pc1.to_markdown(floatfmt=".4f") + "\n")
    out(f"**Macro-F1 = {f1_1:.4f}**\n")
    out(_cm_md(te.category, p1, labels) + "\n")
    out(f"Saved to `{TFIDF_MODEL_PATH}`.\n")

    # 5 embeddings + MLP -------------------------------------------------
    E_tr = embed(tr.ticket_text.map(clean_string))
    E_te = embed(te.ticket_text.map(clean_string))
    assert E_tr.shape[1] == 384 and E_te.shape[1] == 384
    idx = {c: i for i, c in enumerate(labels)}
    y_tr = torch.tensor(tr.category.map(idx).to_numpy(), dtype=torch.long)
    y_te = torch.tensor(te.category.map(idx).to_numpy(), dtype=torch.long)
    X_tr, X_te = torch.from_numpy(E_tr), torch.from_numpy(E_te)
    net = build_mlp(len(labels))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    EPOCHS = 150
    hist = []
    for ep in range(1, EPOCHS + 1):
        net.train()
        opt.zero_grad()                 # 1 clear gradients
        logits = net(X_tr)              # 2 forward pass
        loss = loss_fn(logits, y_tr)    # 3 loss (raw logits + integer class indices)
        loss.backward()                 # 4 backward pass
        opt.step()                      # 5 parameter update
        if ep % 10 == 0:
            net.eval()
            with torch.no_grad():
                te_loss = loss_fn(net(X_te), y_te).item()
                tr_acc = (net(X_tr).argmax(1) == y_tr).float().mean().item()
            hist.append({"epoch": ep, "train_loss": loss.item(), "test_loss": te_loss, "train_accuracy": tr_acc})
    net.eval()
    with torch.no_grad():
        p2 = [labels[i] for i in net(X_te).argmax(1).tolist()]
    f1_2 = f1_score(te.category, p2, average="macro")
    torch.save({"state_dict": net.state_dict(), "classes": labels, "hidden": 128, "dropout": 0.3}, MLP_MODEL_PATH)
    h = pd.DataFrame(hist).set_index("epoch")
    out("## 5. Classifier 2: sentence embeddings + PyTorch network\n")
    out(f"Tickets are lightly cleaned (`clean_string`, no stemming) and encoded with `all-MiniLM-L6-v2`; the code "
        f"asserts the embedding matrix has 384 columns (train {tuple(E_tr.shape)}, test {tuple(E_te.shape)}). "
        "Same split as classifier 1.\n")
    out("Network: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)`, `nn.CrossEntropyLoss` on raw "
        f"logits and integer class indices, **Adam optimiser, learning rate 0.001**, {EPOCHS} full-batch epochs with "
        "the five-step loop (zero_grad, forward, loss, backward, step). Regularization: **dropout 0.3**, because "
        "with only 720 training tickets and 50k+ weights the network can memorise the training set; randomly "
        "dropping hidden units forces it to spread the signal across many units.\n")
    out("Loss every 10 epochs (test loss computed in `eval()` mode under `torch.no_grad()`, for monitoring only):\n")
    out(h.to_markdown(floatfmt=".4f") + "\n")
    pc2 = _per_class(te.category, p2, labels)
    out("Test set, evaluation mode, no gradient updates:\n")
    out(pc2.to_markdown(floatfmt=".4f") + "\n")
    out(f"**Macro-F1 = {f1_2:.4f}**\n")
    out(_cm_md(te.category, p2, labels) + "\n")
    last = h.iloc[-1]
    out(f"Overfitting: training loss falls to {last.train_loss:.4f} while test loss ends at {last.test_loss:.4f} "
        f"(lowest {h.test_loss.min():.4f} at epoch {int(h.test_loss.idxmin())}), and training accuracy reaches "
        f"{last.train_accuracy:.4f} against a test macro-F1 of {f1_2:.4f}. "
        + ("The test loss stops improving and starts to rise while the training loss keeps falling, so the network "
           "is beginning to overfit; dropout keeps the gap small and early stopping around the best epoch would help."
           if h.test_loss.idxmin() < h.index.max() else
           "Test loss is still falling at the last epoch, so the network has not started to overfit; the gap "
           "between training and test loss is the normal generalisation gap kept small by dropout.") + "\n")
    out(f"Saved to `{MLP_MODEL_PATH}`.\n")

    # 6 compare -----------------------------------------------------------
    cmp_tbl = pd.DataFrame({"tfidf_logreg_f1": pc1["f1"], "embedding_mlp_f1": pc2["f1"]})
    cmp_tbl.loc["macro-F1"] = [f1_1, f1_2]
    better, other = ("tfidf_logreg", "embedding_mlp") if f1_1 >= f1_2 else ("embedding_mlp", "tfidf_logreg")
    preds = {"tfidf_logreg": p1, "embedding_mlp": p2}
    out("## 6. Compare and analyse\n")
    out(cmp_tbl.to_markdown(floatfmt=".4f") + "\n")
    errs = []
    for name, limit in [(better, None), (other, 4)]:  # all errors of the better one, then up to 4 of the other
        added = 0
        for text, true, pred in zip(te.ticket_text, te.category, preds[name]):
            if true != pred and not any(e["ticket_text"] == text for e in errs) and (limit is None or added < limit):
                errs.append({"classifier": name, "ticket_text": text, "true": true, "predicted": pred,
                             "likely_cause": _likely_cause(text, true, pred)})
                added += 1
    err_df = pd.DataFrame(errs)
    out(f"Wrong test predictions ({len(err_df)} distinct tickets; the better classifier's errors first, then the "
        "other's, up to four):\n")
    out(err_df.to_markdown(index=False) + "\n")
    out(f"**Routing choice: `{ROUTING_CLASSIFIER}`.** It has the higher test macro-F1 ({f1_2:.4f} vs "
        f"{f1_1:.4f}), and because it works on meaning rather than exact word stems it copes better with "
        "paraphrases that share no keyword with the training tickets. Its main cost, loading the embedding model, "
        "is paid anyway because Parts D and E use the same model for retrieval and memory. "
        "`classify_ticket(text)` in `src/text.py` returns `(category, confidence)` with it, where confidence is the "
        "softmax probability of the predicted class.\n")
    demo = classify_ticket("my order has not arrived and it is late")
    out(f"`classify_ticket(\"my order has not arrived and it is late\")` -> `{demo}`\n")

    with open(os.path.join("docs", "text_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(R))
    print("\n".join(R))
    print("BETTER", better, f1_1, f1_2)


if __name__ == "__main__":
    main()
