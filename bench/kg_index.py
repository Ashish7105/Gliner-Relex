"""Our system as a retriever: GLiNER-Relex pipeline -> entity/relation graph -> Personalized-PageRank retrieval over
(passage/turn <-> entity <-> entity) edges, fused with dense retrieval.  Everything is instrumented for profiling."""
from __future__ import annotations

import re
import time
from collections import defaultdict
from difflib import get_close_matches

import numpy as np
import scipy.sparse as sp

import kg_poc.pipeline as pipeline_mod
from kg_poc.config import Config
from kg_poc.llm import OfflineReasoner
from kg_poc.pipeline import Pipeline
from kg_poc.preprocess import Document, Participant
from kg_poc.util import canon

from .common import Timer, rrf, topk

QUERY_ENT_LABELS = ["person", "organization", "location", "event", "product", "work of art", "date", "other"]
_STOP = set("""what who whom whose which when where why how did does do done is are was were be been being has have had the and for with
from that this these those there their they them his her its our you your but not any all can could would should will shall may might must
about into over under after before since until during while than then also just only very more most some such other another each both few
many much own same too out off per via name named year years month months day days first last one two three new old""".split())


class KGIndex:
    def __init__(self, units: list[dict], extractor, embedder, timer: Timer | None = None, summaries: bool = False,
                 cfg: Config | None = None, dense_vecs: np.ndarray | None = None, use_index: bool = True, use_speakers: bool = True):
        """units: [{id, text (for extraction), ts}] ; display text is kept by the caller."""
        self.timer = timer or Timer()
        self.units = units
        self.uid = {u["id"]: i for i, u in enumerate(units)}
        self.emb = embedder
        self.extractor = extractor
        cfg = cfg or Config()
        cfg.summary_refresh_after = 10 ** 9
        self.pipe = Pipeline(cfg, extractor=extractor, reasoner=OfflineReasoner(), embedder=embedder, now="2026-11-18T00:00:00Z")
        self.pipe.g.use_index = use_index          # False = original full-scan lookups (kept for the equivalence test)
        # instrumentation (does not change behaviour)
        self.timer.wrap(self.pipe.resolver, "resolve", "entity_resolution")
        self.timer.wrap(self.pipe.labels, "search", "label_retrieval")
        if not summaries:                      # profile summaries are not needed for retrieval: skip (measured separately)
            pipeline_mod.refresh_summaries = lambda *a, **k: 0
        t0 = time.perf_counter()
        for u in units:
            if u.get("speaker") and use_speakers:      # dialogue turn: the speaker is the thread's canonical person (guide: chat source)
                d = Document(u["id"], "chat", u["text"], u.get("ts", "2026-01-01T00:00:00Z"), Participant(u["speaker"], role="speaker"),
                             sections=[(0, len(u["text"]))])
            else:
                d = Document(u["id"], "pdf", u["text"], u.get("ts", "2026-01-01T00:00:00Z"), sections=[(0, len(u["text"]))])
            self.pipe.ingest(d)
        self.build_seconds = time.perf_counter() - t0
        self.dense = dense_vecs if dense_vecs is not None else embedder.encode([u["text"] for u in units])
        self._build_graph()

    # ------------------------------------------------------------------ graph for retrieval
    def _build_graph(self):
        g = self.pipe.g
        U = len(self.units)
        ent_ids = [e["id"] for e in g.live_entities() if e["status"] == "active"]
        self.eidx = {e: U + i for i, e in enumerate(ent_ids)}
        n = U + len(ent_ids)
        rows, cols, vals = [], [], []
        pairs = defaultdict(float)
        for m in g.mentions.values():
            if not m["entity_id"] or m["doc_id"] not in self.uid:
                continue
            e = g.resolve_merged(m["entity_id"])
            if e in self.eidx:
                pairs[(self.uid[m["doc_id"]], self.eidx[e])] = 1.0
        self.ent_units = defaultdict(set)
        for (u, e), w in pairs.items():
            rows += [u, e]; cols += [e, u]; vals += [w, w]
            self.ent_units[e].add(u)
        nrel = 0
        for r in g.rels.values():
            if r["status"] != "active":
                continue
            h, t = g.resolve_merged(r["head"]), g.resolve_merged(r["tail"])
            if h in self.eidx and t in self.eidx and h != t:
                rows += [self.eidx[h], self.eidx[t]]; cols += [self.eidx[t], self.eidx[h]]; vals += [r["confidence"]] * 2
                nrel += 1
        A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        deg = np.asarray(A.sum(axis=1)).ravel()
        deg[deg == 0] = 1
        self.P = sp.diags(1.0 / deg) @ A           # row-stochastic transition
        self.n_nodes, self.U = n, U
        self.alias_keys = list(g.aliases.keys())
        self.stats = dict(units=U, entities=len(ent_ids), rel_edges=nrel, mention_edges=len(pairs))

    # ------------------------------------------------------------------ query-time
    def _seed(self, seeds: dict, key: str, fuzzy: bool) -> bool:
        g = self.pipe.g
        hits = [x["id"] for x in g.alias_lookup(key)]
        if not hits and fuzzy:
            near = get_close_matches(key, self.alias_keys, n=1, cutoff=0.88)
            hits = [x["id"] for x in g.alias_lookup(near[0])] if near else []
        found = False
        for h in hits:
            h = g.resolve_merged(h)
            if h in self.eidx:
                ni = self.eidx[h]
                seeds[ni] = seeds.get(ni, 0) + 1.0 / max(len(self.ent_units[ni]), 1)      # node specificity (IDF-like)
                found = True
        return found

    def link_alias(self, question: str) -> dict[int, float]:
        """Model-free query linking: longest-first n-gram match of the question against the graph's alias dictionary."""
        toks = canon(question).split()
        used = [False] * len(toks)
        seeds: dict[int, float] = {}
        for n in range(min(6, len(toks)), 0, -1):
            for i in range(len(toks) - n + 1):
                if any(used[i:i + n]):
                    continue
                gram = " ".join(toks[i:i + n])
                if n == 1 and (gram in _STOP or len(gram) < 3):
                    continue
                if gram in self.pipe.g.aliases and self._seed(seeds, gram, fuzzy=False):
                    for j in range(i, i + n):
                        used[j] = True
        return seeds

    def link_query(self, question: str, mode: str = "gliner") -> dict[int, float]:
        """mode: gliner (model finds the entities) | alias (dictionary only, no model) | alias+gliner (dictionary first,
        model only when it found nothing) | union (both)."""
        t0 = time.perf_counter()
        seeds: dict[int, float] = {}
        if mode in ("alias", "alias+gliner", "union"):
            seeds = self.link_alias(question)
        if mode == "gliner" or mode == "union" or (mode == "alias+gliner" and not seeds):
            ents, _ = self.extractor.run(question, QUERY_ENT_LABELS, ["related to"], 0.3, 0.99)
            for e in ents:
                if e.label != "date":
                    self._seed(seeds, canon(e.text), fuzzy=True)
        self.timer.add("query_entity_linking", time.perf_counter() - t0)
        return seeds

    def ppr(self, seeds: dict[int, float], dense_scores: np.ndarray, passage_weight: float = 0.5, damping: float = 0.5, top_dense: int = 10,
            iters: int = 25) -> np.ndarray:
        t0 = time.perf_counter()
        s = np.zeros(self.n_nodes)
        if seeds:
            tot = sum(seeds.values())
            for k, v in seeds.items():
                s[k] = v / tot
        if passage_weight > 0:
            top = topk(dense_scores, top_dense)
            w = np.exp(5 * (dense_scores[top] - dense_scores[top].max()))
            for i, wi in zip(top, w / w.sum()):
                s[i] += passage_weight * wi
        if s.sum() == 0:
            return np.zeros(self.U)
        s /= s.sum()
        p = s.copy()
        for _ in range(iters):
            p = (1 - damping) * s + damping * (self.P.T @ p)
        self.timer.add("ppr", time.perf_counter() - t0)
        return p[: self.U]

    def retrieve(self, question: str, qvec: np.ndarray, k: int = 10, mode: str = "hybrid") -> list[int]:
        dense = self.dense @ qvec
        if mode == "dense":
            return topk(dense, k)
        seeds = self.link_query(question)
        pr = self.ppr(seeds, dense)
        if mode == "graph":
            return topk(pr + 1e-9 * dense, k)
        t0 = time.perf_counter()
        out = rrf([topk(dense, 50), topk(pr + 1e-9 * dense, 50)])[:k] if seeds else topk(dense, k)
        self.timer.add("fusion", time.perf_counter() - t0)
        return out
