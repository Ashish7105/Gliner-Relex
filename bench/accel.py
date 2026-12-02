"""Benchmark accelerators: on-disk GLiNER extraction cache (lazy model load), retrieval embedders (MiniLM / Jina v5),
on-disk embedding cache, and a structural graph signature used to prove two ingest runs built the same graph."""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np

from .common import RESULTS


def _h(*parts) -> str:
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()


class CachedExtractor:
    """Wraps GlinerExtractor.run with a disk cache.  The model is only loaded when a call misses the cache, so warm
    re-ingests need neither the GPU nor the RAM.  Cold (uncached) inference seconds are tracked for the profile."""

    def __init__(self, model_name: str, device: str | None = None):
        self.model_name, self.device = model_name, device
        slug = model_name.replace("/", "_")
        self.path = RESULTS / f"extract_cache_{slug}.pkl"
        self.cache: dict[str, bytes] = pickle.loads(self.path.read_bytes()) if self.path.exists() else {}
        self._inner = None
        self.hits = self.misses = 0
        self.cold_seconds = 0.0
        self.dirty = False

    @property
    def inner(self):
        if self._inner is None:
            from kg_poc.extractor import GlinerExtractor
            self._inner = GlinerExtractor(self.model_name)
        return self._inner

    def run(self, text, ent_labels, rel_labels, ent_thr, rel_thr):
        key = _h(self.model_name, text, "|".join(ent_labels), "|".join(rel_labels), ent_thr, rel_thr)
        blob = self.cache.get(key)
        if blob is not None:
            self.hits += 1
            return pickle.loads(blob)                       # fresh objects every call: the pipeline mutates them
        self.misses += 1
        t = time.perf_counter()
        out = self.inner.run(text, ent_labels, rel_labels, ent_thr, rel_thr)
        self.cold_seconds += time.perf_counter() - t
        self.cache[key] = pickle.dumps(out)
        self.dirty = True
        return out

    def save(self):
        if self.dirty:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(self.cache))
            tmp.replace(self.path)
            self.dirty = False

    def __getattr__(self, name):                            # model, calls, device ... only when really needed
        if name.startswith("_") or name in ("inner",):
            raise AttributeError(name)
        return getattr(self.inner, name)


class Retriever:
    """Dense retrieval embedder with distinct document / query encoders (needed by Jina v5)."""

    def __init__(self, kind: str):
        self.kind = kind
        self.name = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "jina": "jinaai/jina-embeddings-v5-text-small"}[kind]
        self._m = None
        self.seconds = 0.0

    def _load(self):
        if self._m is not None:
            return
        import torch
        from sentence_transformers import SentenceTransformer
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if self.kind == "jina":
            self._m = SentenceTransformer(self.name, trust_remote_code=True, device=dev,
                                          model_kwargs={"dtype": torch.bfloat16 if dev == "cuda" else torch.float32})
            self._m.max_seq_length = 512
        else:
            self._m = SentenceTransformer(self.name, device=dev)

    def docs(self, texts: list[str]) -> np.ndarray:
        cp = RESULTS / "emb_cache" / f"{self.kind}_{_h(*texts)}.npy"
        if cp.exists():
            return np.load(cp)
        self._load()
        t = time.perf_counter()
        kw = dict(task="retrieval", prompt_name="document") if self.kind == "jina" else {}
        # sort by length so batches are homogeneous (faster), then restore order
        order = np.argsort([len(x) for x in texts])
        v = self._m.encode([texts[i] for i in order], normalize_embeddings=True, show_progress_bar=False, batch_size=16, **kw)
        out = np.zeros_like(v, dtype=np.float32)
        out[order] = v
        self.seconds += time.perf_counter() - t
        cp.parent.mkdir(exist_ok=True)
        np.save(cp, out)
        return out

    def queries(self, qs: list[str]) -> np.ndarray:
        cp = RESULTS / "emb_cache" / f"{self.kind}_q_{_h(*qs)}.npy"
        if cp.exists():
            return np.load(cp)
        self._load()
        t = time.perf_counter()
        kw = dict(task="retrieval", prompt_name="query") if self.kind == "jina" else {}
        v = np.asarray(self._m.encode(qs, normalize_embeddings=True, show_progress_bar=False, batch_size=32, **kw), dtype=np.float32)
        self.seconds += time.perf_counter() - t
        cp.parent.mkdir(exist_ok=True)
        np.save(cp, v)
        return v


def graph_signature(g) -> dict:
    """Content signature of a graph independent of random uuid ids (ids -> creation-order ordinals)."""
    ordn = {eid: i for i, eid in enumerate(g.entities)}
    ents = [(ordn[e["id"]], e["type"], e["name"], e["status"], ordn.get(e.get("merged_into"))) for e in g.entities.values()]
    ali = sorted((n, a["kind"], ordn[a["entity_id"]]) for n, lst in g.aliases.items() for a in lst)
    rels = [(r["id"], ordn[r["head"]], ordn[r["tail"]], r["type"], r["status"], round(r["confidence"], 4),
             r.get("valid_from"), r.get("valid_till")) for r in g.rels.values()]
    men = [(m["id"], ordn.get(m["entity_id"]) if m["entity_id"] else None, (m["resolve"] or {}).get("method")) for m in g.mentions.values()]
    blob = json.dumps([ents, ali, rels, men], default=str)
    return dict(entities=len(ents), aliases=len(ali), rels=len(rels), mentions=len(men), sha=hashlib.sha1(blob.encode()).hexdigest()[:16])
