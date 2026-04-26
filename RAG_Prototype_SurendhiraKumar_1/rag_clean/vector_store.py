"""
vector_store.py
---------------
Pure Python TF-IDF embedder + cosine similarity search.
Zero downloads. Zero API calls. Works on any Python version.

Author: Surendhira Kumar | IN226096002
"""

import os, math, json, re

STORE_PATH = "./kb_store.json"

_store = {"docs": [], "vocab": {}, "idf": {}, "matrix": []}


# ── tiny TF-IDF engine ──────────────────────────────────

def _tokenize(text: str) -> list:
    return re.findall(r"[a-z]+", text.lower())

def _tf(tokens: list) -> dict:
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    total = max(len(tokens), 1)
    return {t: c / total for t, c in freq.items()}

def _cosine(a: list, b: list) -> float:
    dot  = sum(x * y for x, y in zip(a, b))
    na   = math.sqrt(sum(x*x for x in a))
    nb   = math.sqrt(sum(x*x for x in b))
    return dot / (na * nb + 1e-9)

def _vec(tf_dict: dict, vocab: list, idf: dict) -> list:
    return [tf_dict.get(w, 0) * idf.get(w, 0) for w in vocab]


def build_index(chunks: list) -> dict:
    """Fit TF-IDF on all chunks and save to disk."""
    global _store
    docs  = [c["text"] for c in chunks]
    metas = [{"page": c["page"], "chunk_id": c["chunk_id"]} for c in chunks]
    N     = len(docs)

    print(f"[VectorStore] Building TF-IDF index over {N} chunks ...")

    # Tokenize
    tokenized = [_tokenize(d) for d in docs]

    # Build vocab
    vocab_set = set()
    for toks in tokenized:
        vocab_set.update(toks)
    vocab = sorted(vocab_set)

    # IDF
    idf = {}
    for w in vocab:
        df = sum(1 for toks in tokenized if w in toks)
        idf[w] = math.log((N + 1) / (df + 1)) + 1

    # TF-IDF matrix
    matrix = []
    for toks in tokenized:
        tf = _tf(toks)
        matrix.append(_vec(tf, vocab, idf))

    _store = {"docs": docs, "metas": metas, "vocab": vocab, "idf": idf, "matrix": matrix}

    with open(STORE_PATH, "w") as f:
        json.dump(_store, f)

    print(f"[VectorStore] Saved index to '{STORE_PATH}'")
    return _store


def load_index() -> dict:
    """Load index from disk."""
    global _store
    if not os.path.exists(STORE_PATH):
        raise FileNotFoundError(f"No index found at '{STORE_PATH}'. Run ingest first.")
    with open(STORE_PATH) as f:
        _store = json.load(f)
    print(f"[VectorStore] Loaded index ({len(_store['docs'])} chunks)")
    return _store


def search(store: dict, query: str, k: int = 4) -> list:
    """Return top-k chunks most relevant to query."""
    vocab  = store["vocab"]
    idf    = store["idf"]
    matrix = store["matrix"]
    docs   = store["docs"]
    metas  = store["metas"]

    q_tokens = _tokenize(query)
    q_tf     = _tf(q_tokens)
    q_vec    = _vec(q_tf, vocab, idf)

    scores = [(i, _cosine(q_vec, matrix[i])) for i in range(len(docs))]
    scores.sort(key=lambda x: x[1], reverse=True)

    hits = []
    for i, score in scores[:k]:
        if score > 0:
            hits.append({
                "text":  docs[i],
                "page":  metas[i]["page"],
                "score": round(score, 3),
            })
    return hits
