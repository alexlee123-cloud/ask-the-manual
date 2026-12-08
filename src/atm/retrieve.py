"""Vector search over the indexed manual chunks (Chroma, stored on disk)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from atm import config


@dataclass
class Hit:
    text: str
    title: str
    location: str
    doc_id: str
    distance: float
    machine: str = ""

    @property
    def citation(self) -> str:
        return f"{self.title}, {self.location}"


def get_collection(reset: bool = False, embedding_function=None):
    """Open (or create) the Chroma collection.

    Chroma's default embedding model (all-MiniLM-L6-v2, run locally) is used
    unless another embedding_function is passed in; swapping it is one of the
    experiments planned for Week 6.
    """
    import chromadb

    client = chromadb.PersistentClient(path=str(config.INDEX_DIR))
    if reset:
        try:
            client.delete_collection(config.COLLECTION)
        except Exception:  # collection did not exist yet
            pass
    kwargs = {"metadata": {"hnsw:space": "cosine"}}
    if embedding_function is not None:
        kwargs["embedding_function"] = embedding_function
    return client.get_or_create_collection(config.COLLECTION, **kwargs)


def _where(machines: list[str] | None):
    if not machines:
        return None
    return {"machine": machines[0]} if len(machines) == 1 else {"machine": {"$in": list(machines)}}


def vector_search(question: str, k: int, collection, machines: list[str] | None = None) -> list[Hit]:
    """Top-k chunks whose embeddings are closest in meaning to the question."""
    res = collection.query(query_texts=[question], n_results=k, where=_where(machines))
    hits = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append(Hit(text, meta["title"], meta["location"], meta["doc_id"], dist, meta.get("machine", "")))
    return hits


# ---------- keyword search (BM25) ----------

STOPWORDS = set(
    "a an the and or of to in on for with is are be do does i my me how what when where which who why can should "
    "must it this that at by from as if any there their under into about".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase words, keeping things like [offset], g28, 1910.147 and 120 psi intact enough to match."""
    words = re.findall(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", text.lower())
    return [w for w in words if w not in STOPWORDS]


class BM25:
    """Okapi BM25 keyword index. Small and dependency-free; ~1,500 chunks index in under a second."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df = Counter(w for tf in self.tfs for w in tf)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for tf, length in zip(self.tfs, self.lens):
            s = 0.0
            for t in terms:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self.avg))
            out.append(s)
        return out


_keyword_cache: dict = {}


def _keyword_index(collection):
    """BM25 over every chunk in the collection, rebuilt only when the collection changes."""
    key = (collection.name, getattr(collection, "id", None), collection.count())
    if key not in _keyword_cache:
        data = collection.get(include=["documents", "metadatas"])
        _keyword_cache.clear()
        _keyword_cache[key] = (data["ids"], data["documents"], data["metadatas"], BM25(data["documents"]))
    return _keyword_cache[key]


def keyword_search(question: str, k: int, collection, machines: list[str] | None = None) -> list[Hit]:
    ids, docs, metas, bm25 = _keyword_index(collection)
    scored = [
        (s, i)
        for i, s in enumerate(bm25.scores(question))
        if s > 0 and (not machines or metas[i].get("machine") in machines)
    ]
    scored.sort(reverse=True)
    return [
        Hit(docs[i], metas[i]["title"], metas[i]["location"], metas[i]["doc_id"], -s, metas[i].get("machine", ""))
        for s, i in scored[:k]
    ]


# ---------- hybrid search and machine detection ----------

MACHINE_WORDS = {"haas-mill": ("mill", "mills", "vf-", "vm-", "umc"), "haas-lathe": ("lathe", "lathes", "st-", "chuck", "tailstock", "collet")}


def detect_machines(question: str) -> list[str] | None:
    """If the question names exactly one machine (mill or lathe), search that manual plus the safety documents.

    The Haas mill and lathe manuals share many near-identical pages, so a lathe
    question often matched the mill manual. Returns None when the question names
    no machine or both, so nothing is filtered.
    """
    q = question.lower()
    named = [m for m, words in MACHINE_WORDS.items() if any(re.search(rf"\b{re.escape(w)}", q) for w in words)]
    if len(named) != 1:
        return None
    return [named[0], "general-safety"]


def _key(h: Hit) -> tuple:
    return (h.doc_id, h.location, h.text[:80])


def search(
    question: str,
    k: int = config.TOP_K,
    collection=None,
    machines: list[str] | None = None,
    mode: str | None = None,
    auto_machine: bool | None = None,
) -> list[Hit]:
    """Top-k chunks for the question.

    mode "vector": meaning-based search only (the Week 4 prototype).
    mode "hybrid" (default): vector + BM25 keyword search, merged with
      reciprocal rank fusion, so exact terms like [OFFSET], G28 or "120 psi" are not missed.
    auto_machine: when no machine filter is given, limit the search to the machine
      the question names (see detect_machines).
    """
    collection = collection or get_collection()
    mode = mode or config.SEARCH_MODE
    if auto_machine is None:
        auto_machine = config.AUTO_MACHINE
    if not machines and auto_machine:
        machines = detect_machines(question)
        if machines and not any(m["machine"] in machines for m in _keyword_index(collection)[2]):
            machines = None  # those manuals aren't indexed, so don't filter everything out
    if mode == "vector":
        return vector_search(question, k, collection, machines)

    pool = max(k * 3, 20)
    fused: dict[tuple, list] = {}
    for results in (vector_search(question, pool, collection, machines), keyword_search(question, pool, collection, machines)):
        for rank, hit in enumerate(results):
            entry = fused.setdefault(_key(hit), [0.0, hit])
            entry[0] += 1.0 / (config.RRF_K + rank + 1)
    ranked = sorted(fused.values(), key=lambda e: e[0], reverse=True)[:k]
    return [hit for _, hit in ranked]


def indexed_manuals(collection=None) -> dict[str, dict]:
    """Manuals in the index, keyed by title: their machine family and chunk count."""
    collection = collection or get_collection()
    out: dict[str, dict] = {}
    metas = collection.get(include=["metadatas"])["metadatas"] or []
    for m in metas:
        entry = out.setdefault(m["title"], {"machine": m.get("machine", "other"), "chunks": 0})
        entry["chunks"] += 1
    return out
