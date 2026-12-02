"""Entity resolution (guide section 13.5 - 13.9).

Mention -> parse name -> candidates (alias lookup + fuzzy) -> score (name compatibility + context signals) ->
decision band (link / possible / new / ambiguous->reasoner->review) -> idempotent writes
(Mention, RESOLVES_TO, Alias, pending_changes + 1).  A wrong merge is worse than a duplicate, so doubt = separate.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import numpy as np

from .graph import Graph, is_current
from .util import canon, new_id

TITLES = {"dr", "mr", "mrs", "ms", "miss", "prof", "shri", "smt", "sir", "mx", "er"}
ORG_NOISE = {"pvt", "ltd", "inc", "llc", "the", "and", "of", "limited", "private"}


def parse_name(text: str, etype: str) -> dict:
    t = re.sub(r"\s+", " ", text.strip())
    out = dict(raw=t, norm=canon(t), title=None, given=None, family=None, single=None, initial=False, tokens=[])
    if etype != "person":
        out["tokens"] = [w for w in canon(t).split() if w not in ORG_NOISE]
        return out
    if "," in t and len(t.split(",")) == 2:                  # surname-first: "Rao, Amit"
        fam, giv = [x.strip() for x in t.split(",")]
        t = f"{giv} {fam}"
    words = [w for w in re.split(r"\s+", t.replace(".", ". ").strip()) if w]
    toks = []
    for w in words:
        wn = canon(w)
        if wn in TITLES and out["title"] is None and len(words) > 1:
            out["title"] = wn
        elif wn:
            toks.append(wn)
    out["tokens"] = toks
    if len(toks) == 1:
        out["single"] = toks[0]
    elif len(toks) >= 2:
        out["given"], out["family"] = " ".join(toks[:-1]), toks[-1]
        out["initial"] = len(toks[0]) == 1
    return out


def _sim(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _sim_at_least(a: str, b: str, thr: float) -> bool:
    """Same truth value as `_sim(a, b) >= thr`, but the two cheap upper bounds (length, character multiset) reject
    almost every non-match without running the expensive matching-blocks search."""
    sm = SequenceMatcher(None, a, b)
    return sm.real_quick_ratio() >= thr and sm.quick_ratio() >= thr and sm.ratio() >= thr


def name_compat(m: dict, e: dict, etype: str) -> float | None:
    """Compatibility score in [0,1] or None on explicit conflict. Missing parts are unknown, not conflict (13.5)."""
    if etype != "person":
        if m["norm"] == canon(e["name"]):
            return 1.0
        r = _sim(m["norm"], canon(e["name"]))
        if r >= 0.88:
            return r
        mt, et = set(m["tokens"]), set(canon(e["name"]).split()) - ORG_NOISE
        if mt and et and (mt < et or et < mt):                    # "Heritage" vs "Heritage Hospitals", either direction
            return 0.7
        return None
    eg, ef = (e.get("given") or "").lower() or None, (e.get("family") or "").lower() or None
    if m["single"]:
        t = m["single"]
        if t == canon(e["name"]):          # the mention IS the entity's whole name (a chat speaker's first name): exact match,
            return 1.0                     # scored like an exact two-word match. Before: a bare "Caroline" scored 0.6 -> "possible"
                                           # -> a new entity per mention, and once two exist no mention can ever link again.
        best = max([_sim(t, x) for x in (eg, ef) if x] or [0])
        return 0.6 if best >= 0.85 else None
    if m["family"] and ef and _sim(m["family"], ef) < 0.85:
        return None
    if m["given"] and eg:
        mg = m["given"]
        if len(mg) == 1 or len(eg) == 1:
            if mg[0] != eg[0]:
                return None
        elif _sim(mg, eg) < 0.8 and not (mg in eg or eg in mg):
            return None
    if m["given"] and m["family"] and eg and ef:
        return 1.0 if (m["given"] == eg and m["family"] == ef) else (0.8 if m["initial"] or len(eg) == 1 else 0.9)
    return 0.6


@dataclass
class Context:
    doc_id: str
    chunk_text: str
    chunk_vec: np.ndarray | None
    doc_ts: str
    emails: list = field(default_factory=list)          # emails known for THIS mention (headers)
    participants: set = field(default_factory=set)      # entity ids already resolved in this doc (sender/recipients)
    org_ids: set = field(default_factory=set)           # organisation entities seen in the same chunk
    mention_title: str | None = None


@dataclass
class Resolution:
    action: str                       # link | new | possible | ambiguous
    entity_id: str | None
    score: float
    method: str
    candidates: list = field(default_factory=list)
    reasons: list = field(default_factory=list)


class Resolver:
    def __init__(self, g: Graph, cfg, embedder, reasoner=None):
        self.g, self.cfg, self.emb = g, cfg, embedder
        self.reasoner = reasoner

    # ------------------------------------------------------------ candidates (13.8)
    def candidates(self, parsed: dict, etype: str) -> list[dict]:
        g, seen, out = self.g, set(), []
        keys = {parsed["norm"]} | set(parsed["tokens"])
        for k in keys:
            for e in g.alias_lookup(k, etype):
                if e["id"] not in seen:
                    seen.add(e["id"]); out.append(e)
        pool = g.fuzzy_pool(etype, parsed["norm"]) if g.use_index else g.live_entities()
        for e in pool:                                           # fuzzy spelling: Rao / Raao
            if e["type"] == etype and e["id"] not in seen and e["status"] == "active":
                hit = _sim_at_least(parsed["norm"], canon(e["name"]), 0.85) if g.use_index else _sim(parsed["norm"], canon(e["name"])) >= 0.85
                if hit:
                    seen.add(e["id"]); out.append(e)
        return out

    # ------------------------------------------------------------ signals (13.6)
    def signals(self, e: dict, ctx: Context) -> tuple[float, list[str]]:
        g, s, why = self.g, 0.0, []
        if ctx.emails and e.get("emails"):
            if set(ctx.emails) & set(e["emails"]):
                s += 0.5; why.append("same email")
            else:
                s -= 0.1; why.append("different email")
        cur_orgs = {r["tail"] for r in g.rels_of(e["id"], direction="out") if r["type"] == "works at" and is_current(r)}
        if cur_orgs and ctx.org_ids:
            if cur_orgs & ctx.org_ids:
                s += 0.2; why.append("same organization")
            else:
                s -= 0.15; why.append("different organization")
        role_terms = set()
        for r in g.rels_of(e["id"], direction="out"):
            if r["type"] in ("has role", "member of") and is_current(r):
                role_terms |= set(canon(g.entities[r["tail"]]["name"]).split())
        if e.get("role"):
            role_terms |= set(canon(e["role"]).split())
        text_l = ctx.chunk_text.lower()
        if any(len(t) > 4 and t[:6] in text_l for t in role_terms):
            s += 0.15; why.append("role words match")
        if ctx.mention_title == "dr" and e.get("title") == "dr":
            s += 0.05; why.append("title Dr")
        if e["id"] in ctx.participants:
            s += 0.15; why.append("same thread")
        shared = len(g.neighbours(e["id"]) & g.doc_entities(ctx.doc_id))
        if shared:
            s += min(0.1 * shared, 0.3); why.append(f"{shared} shared neighbour(s)")
        if ctx.chunk_vec is not None and e.get("embedding") is not None:
            sim = float(np.dot(ctx.chunk_vec, e["embedding"]))
            if sim > self.cfg.profile_similarity_min:
                s += 0.2 * sim; why.append(f"profile sim {sim:.2f}")
        return s, why

    # ------------------------------------------------------------ decision (13.7)
    def decide(self, text: str, etype: str, ctx: Context) -> tuple[Resolution, dict]:
        parsed = parse_name(text, etype)
        cands = []
        for e in self.candidates(parsed, etype):
            nc = name_compat(parsed, e, etype)
            if nc is not None:
                cands.append((e, nc))
        scored = []
        unique = 0.3 if len(cands) == 1 else 0.0
        for e, nc in cands:
            sig, why = self.signals(e, ctx)
            scored.append((max(0.0, min(1.0, 0.55 * nc + unique + sig)), e, why, nc))
        scored.sort(key=lambda x: -x[0])
        cl = [dict(id=e["id"], name=e["name"], score=round(sc, 3), why=why) for sc, e, why, _ in scored]
        c = self.cfg
        if not scored:
            return Resolution("new", None, 0.0, "no_candidate"), parsed
        top = scored[0]
        second = scored[1][0] if len(scored) > 1 else 0.0
        if top[0] >= c.resolve_high and top[0] - second >= c.resolve_margin:
            return Resolution("link", top[1]["id"], top[0], "alias+context:" + ",".join(top[2]), cl, top[2]), parsed
        if len(scored) > 1 and top[0] >= c.resolve_possible:                 # close margin -> reasoner, then review
            pick = self.reasoner.choose(text, ctx, cl) if self.reasoner else None
            if pick:
                return Resolution("link", pick, top[0], "reasoner", cl), parsed
            return Resolution("ambiguous", None, top[0], "no_margin", cl), parsed
        if top[0] >= c.resolve_possible:
            return Resolution("possible", None, top[0], "medium_score", cl, top[2]), parsed
        return Resolution("new", None, top[0], "low_score", cl), parsed

    # ------------------------------------------------------------ writes (13.9)
    def _write_names(self, e: dict, parsed: dict, etype: str, emails: list):
        g = self.g
        if etype == "person":
            fuller = len(parsed["tokens"]) > len(canon(e["name"]).split())
            if parsed["family"] and (fuller or not e.get("family")):
                e["given"], e["family"] = parsed["given"], parsed["family"]
                g.rename(e, " ".join(w.capitalize() for w in parsed["tokens"]))
            elif parsed["single"] and not e.get("family") and not e.get("given"):
                pass
            if parsed["title"] and not e.get("title"):
                e["title"] = parsed["title"]
            if parsed["family"] and parsed["given"]:
                g.add_alias(canon(f"{parsed['given']} {parsed['family']}"), e["id"], "full")
            if parsed["given"]:
                g.add_alias(parsed["given"], e["id"], "given")
            if parsed["family"]:
                g.add_alias(parsed["family"], e["id"], "family")
            if parsed["single"]:
                g.add_alias(parsed["single"], e["id"], "given")
            if parsed["title"]:
                g.add_alias(canon(f"{parsed['title']} {parsed['family'] or parsed['single'] or parsed['given']}"), e["id"], "family")
        else:
            g.add_alias(parsed["norm"], e["id"], "full")
        for em in emails:
            if em and em.lower() not in e["emails"]:
                e["emails"].append(em.lower())

    def resolve(self, mention_id: str, text: str, etype: str, ctx: Context, now: str) -> Resolution:
        g = self.g
        res, parsed = self.decide(text, etype, ctx)
        parsed["title"] = parsed["title"] or ctx.mention_title
        if res.action == "link":
            e = g.entities[res.entity_id]
            if parsed["title"] and not e.get("title"):
                e["title"] = parsed["title"]
            self._write_names(e, parsed, etype, ctx.emails)
            g.resolve_mention(mention_id, e["id"], res.score, res.method, now)
            return res
        title = parsed["title"]
        name = " ".join(w.capitalize() for w in parsed["tokens"]) if etype == "person" else text.strip()
        e = g.create_entity(etype, name, now, given=parsed["given"] or (parsed["single"] if parsed["single"] and not title else None),
                            family=parsed["family"] or (parsed["single"] if parsed["single"] and title else None), title=title)
        self._write_names(e, parsed, etype, ctx.emails)
        g.resolve_mention(mention_id, e["id"], max(res.score, 0.5), "new_entity:" + res.method, now)
        if res.action in ("possible", "ambiguous"):
            for c in res.candidates[:2]:
                g.possible.append(dict(a=e["id"], b=c["id"], score=c["score"], status="pending"))
            if res.action == "ambiguous":
                g.review.append(dict(kind="ambiguous_mention", mention=mention_id, text=text, entity=e["id"],
                                     candidates=res.candidates, status="open"))
        return res
