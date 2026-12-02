"""End-to-end pipeline (guide sections 8, 12.1, 12.9, 13, 14).

clean -> chunk -> embed -> retrieve labels -> GLiNER-Relex -> score check -> (LLM fallback, validate, upsert,
ONE rerun) -> verify uncertain band -> entity resolution -> temporal fact write -> usage update -> summaries.
"""
from __future__ import annotations

import re
from collections import Counter

from .config import Config
from .extractor import Ent, GlinerExtractor, Triple
from .graph import Graph
from .label_store import LabelStore
from .llm import BaseReasoner, make_reasoner, sentence_of, sentences as sentences_of, supported_by
from .preprocess import Chunk, Document, chunk_document
from .profiles import refresh_summaries
from .resolver import Context, Resolver
from .temporal import date_cue, find_dates, parse_date, write_fact
from .util import Embedder, canon, now_iso, sha

TITLE_BEFORE = re.compile(r"\b(dr|mr|mrs|ms|prof|shri|smt)\.?\s+$", re.I)


class Pipeline:
    def __init__(self, cfg: Config | None = None, extractor=None, reasoner: BaseReasoner | None = None, now: str | None = None, embedder=None):
        self.cfg = cfg or Config()
        self.emb = embedder or Embedder(self.cfg.embed_model)
        self.labels = LabelStore(self.emb, self.cfg)
        self.g = Graph()
        self.g.use_doc_date = self.cfg.estimate_valid_from_from_doc_date
        self.extractor = extractor or GlinerExtractor(self.cfg.model_name)
        self.reasoner = reasoner or make_reasoner(self.cfg.max_llm_calls_per_day)
        self.resolver = Resolver(self.g, self.cfg, self.emb, self.reasoner)
        self.now = now
        self.stats = Counter()
        self.chunk_log: list[dict] = []          # per-chunk: labels retrieved / fired / quality (12.4 step 5)
        self.doc_texts: dict[str, str] = {}      # cleaned text per document (windows for orphan repair)
        self._participants: dict = {}
        self.raw_triples: list[dict] = []        # every candidate triple + score, for threshold tuning (8.3)
        self.dropped: list[dict] = []            # triples under threshold, kept for repair + threshold tuning

    def _now(self) -> str:
        return now_iso(self.now)

    # =============================================================== public
    def ingest(self, doc: Document) -> None:
        g = self.g
        g.add_document(doc)
        self.doc_texts[doc.id] = doc.text
        now = self._now()
        self._header_facts(doc, now)
        for ch in chunk_document(doc, self.cfg.chunk_words, self.cfg.chunk_overlap):
            self.process_chunk(doc, ch)
        self.labels.lifecycle(self.stats["chunks"])
        refresh_summaries(g, self.emb, now, self.cfg.summary_refresh_after)
        self.stats["docs"] += 1

    # =============================================================== header facts (email metadata)
    def _header_facts(self, doc: Document, now: str) -> None:
        if not doc.sender:
            return
        parts = [doc.sender] + list(doc.recipients)
        ids = []
        for p in parts:
            if not p.name:
                continue
            mid = f"{doc.id}:hdr:{canon(p.name)}"
            self.g.add_mention(mid, doc.id, p.name, (-1, -1), "header", doc.ts, 1.0, "person", f"{p.role} of {doc.id}")
            ctx = Context(doc.id, p.name, None, doc.ts, emails=[p.email] if p.email else [], participants=set(ids))
            if self.g.mentions[mid]["entity_id"] is None:
                self.resolver.resolve(mid, p.name, "person", ctx, now)
            ids.append(self.g.mentions[mid]["entity_id"])
        self._participants[doc.id] = set(ids)
        if doc.source == "email" and len(ids) > 1:
            for rid, p in zip(ids[1:], parts[1:]):
                mid = f"{doc.id}:hdr:{canon(p.name)}"
                write_fact(self.g, self.labels, ids[0], rid, "sent to", 1.0, mid, now,
                           valid=dict(date=doc.ts[:10], precision="day", basis="document_date"), doc_ts=doc.ts, extractor="header")

    # =============================================================== one chunk
    def process_chunk(self, doc: Document, ch: Chunk) -> None:
        cfg, labels = self.cfg, self.labels
        self.stats["chunks"] += 1
        qv = self._chunk_vec = self.emb.one(ch.text)       # computed once, reused by entity resolution
        ent_recs = labels.search(qv, ch.text, "entity_type", cfg.top_k_entity, core=cfg.core_entities)
        rel_recs = labels.search(qv, ch.text, "relation_type", cfg.top_k_relation)
        ents, triples, dropped = self._extract(ch, ent_recs, rel_recs)
        quality = self.score_check(ents, triples, dropped)
        log = dict(doc=doc.id, chunk=ch.idx, retrieved_rel=[r.name for r in rel_recs],
                   retrieved_ent=[r.name for r in ent_recs], quality=quality, fallback=False, retry_low=False)

        if quality["skip"]:
            self.stats["chunks_skipped_no_facts"] += 1
        elif quality["low"] and cfg.fallback_enabled:
            log["fallback"] = True
            ents, triples, dropped, still_low = self._fallback(ch, qv, ents, triples, ent_recs, rel_recs, dropped)
            log["retry_low"] = still_low
            if still_low:                                    # one rerun only, then the review queue (12.8)
                self.g.review.append(dict(kind="low_confidence_chunk", doc=doc.id, chunk=ch.idx, reasons=quality["reasons"], status="open"))
                self.stats["chunks_to_review"] += 1
        triples = self._verify_band(ch, ents, triples, doc)
        self.dropped += [dict(doc=doc.id, chunk=ch.idx, **d) for d in dropped]
        fired = self._commit(doc, ch, ents, triples)
        log["fired_rel"] = sorted(fired)
        self.chunk_log.append(log)

    # =============================================================== extraction + filtering
    def _extract(self, ch: Chunk, ent_recs, rel_recs, ent_extra=(), include_all: bool = False):
        cfg = self.cfg
        ent_names = self.labels.names(ent_recs) + [e for e in ent_extra if e not in {r.name for r in ent_recs}] + ["other"]
        rel_names = self.labels.names(rel_recs)
        low = min(cfg.repair_relation_threshold, cfg.relation_threshold)
        ents, raw = self.extractor.run(ch.text, ent_names, rel_names, cfg.entity_threshold, low)
        self._reconcile_types(ents)
        for a, b, txt in find_dates(ch.text):                      # fill date gaps with rules
            inside = [e for e in ents if e.label == "date" and e.start <= a and b <= e.end]
            partial = [e for e in ents if e.label == "date" and a <= e.start and e.end <= b]
            clash = any(e.start < b and a < e.end and e.label != "date" for e in ents)
            if inside or clash:
                continue
            if partial:                                             # widen "1 March" -> "1 March 2026"
                partial[0].start, partial[0].end, partial[0].text = a, b, txt
            else:
                ents.append(Ent(a, b, txt, "date", 0.9))
        raw = list(raw) + self._rule_triples(ch, ents, raw)
        keep, dropped = [], []
        for t in raw:
            self.raw_triples.append(dict(doc=ch.doc_id, head=ents[t.head].text, relation=t.relation, tail=ents[t.tail].text, score=t.score))
            thr = cfg.per_relation_threshold.get(t.relation, cfg.relation_threshold)
            ok, why = self._type_ok(ents[t.head], ents[t.tail], t.relation)
            if not ok:
                dropped.append(dict(head=ents[t.head].text, relation=t.relation, tail=ents[t.tail].text, score=t.score, why=why)); continue
            if t.score < thr:
                dropped.append(dict(head=ents[t.head].text, relation=t.relation, tail=ents[t.tail].text, score=t.score, why="below_threshold"))
                continue
            sent = sentence_of(ch.text, min(ents[t.head].start, ents[t.tail].start), max(ents[t.head].end, ents[t.tail].end))
            t.support = sent[2] if sent else ""
            keep.append(t)
        return ents, keep, dropped

    _JOIN = re.compile(r"\b(joined|left|resigned from|quit|stepped down from)\b", re.I)

    def _rule_triples(self, ch: Chunk, ents: list[Ent], existing: list[Triple]) -> list[Triple]:
        """Rule-based join/leave cues (14.7): person ... joined/left ... organization -> works at (start/end decided later)."""
        out = []
        have = {(t.head, t.tail) for t in existing if t.relation == "works at" and t.score >= self.cfg.relation_threshold}
        for s0, s1, s in sentences_of(ch.text):
            for m in self._JOIN.finditer(s):
                v = s0 + m.start()
                heads = [i for i, e in enumerate(ents) if e.label == "person" and s0 <= e.start and e.end <= v]
                tails = [i for i, e in enumerate(ents) if e.label == "organization" and e.start >= s0 + m.end() and e.end <= s1]
                if heads and tails and (heads[-1], tails[0]) not in have:
                    out.append(Triple(heads[-1], tails[0], "works at", 0.7, "rule"))
                    have.add((heads[-1], tails[0]))
        return out

    def _reconcile_types(self, ents: list[Ent]) -> None:
        """NER noise guard: if the graph already knows this exact name as ONE type (seen >= 2 times), adopt that type."""
        g = self.g
        for e in ents:
            if e.label in ("date",):
                continue
            ms = [x for x in g.alias_lookup(canon(e.text)) if x["type"] != e.label]
            same = [x for x in g.alias_lookup(canon(e.text)) if x["type"] == e.label]
            if len(ms) == 1 and not same and (len(g.mentions_of(ms[0]["id"])) >= 2 or e.score < 0.9) and any(
                    a["kind"] == "full" for a in g.aliases.get(canon(e.text), []) if a["entity_id"] == ms[0]["id"]):
                e.label = ms[0]["type"]
                self.stats["types_reconciled"] += 1

    def _type_ok(self, h: Ent, t: Ent, rel: str) -> tuple[bool, str]:
        """12.3: head/tail type constraints cut false triples. 'other' is allowed and retyped later."""
        rec = self.labels.by_name(rel, "relation_type")
        if not rec:
            return True, ""
        if rec.head_types and h.label not in rec.head_types and h.label != "other":
            return False, f"head_type:{h.label}"
        if rec.tail_types and t.label not in rec.tail_types and t.label != "other":
            return False, f"tail_type:{t.label}"
        return True, ""

    # =============================================================== score check (12.5)
    def score_check(self, ents, triples, dropped) -> dict:
        real = [e for e in ents if e.label != "date"]
        in_triple = {t.head for t in triples} | {t.tail for t in triples}
        isolated = [i for i, e in enumerate(ents) if e.label not in ("date", "other") and i not in in_triple and e.score >= 0.6]
        other_share = sum(e.label == "other" for e in real) / max(len(real), 1)
        best = max([t.score for t in triples], default=0.0)
        skip = len(real) < 2
        reasons = []
        if not triples and not skip:
            reasons.append("no_triples")
        if triples and best < self.cfg.low_best_score:
            reasons.append("low_best_score")
        if other_share > self.cfg.high_other_share:
            reasons.append("high_other_share")
        if isolated and self.cfg.fallback_on_isolated:
            reasons.append("isolated_entities")
        return dict(skip=skip, low=bool(reasons) and not skip, reasons=reasons, best=round(best, 3),
                    other_share=round(other_share, 2), isolated=len(isolated))

    # =============================================================== LLM fallback (12.1 / 12.9)
    def _fallback(self, ch, qv, ents, triples, ent_recs, rel_recs, dropped):
        self.stats["fallbacks"] += 1
        ent_dicts = [dict(start=e.start, end=e.end, text=e.text, label=e.label) for e in ents]
        prop = self.reasoner.extract(ch.text, ent_dicts, [r.name for r in ent_recs], [r.name for r in rel_recs]) or {}
        valid = []
        for p in prop.get("triples", []):
            span = supported_by(ch.text, p["head"], p["tail"])        # validate against the source sentence
            if span:
                p["support"] = span
                valid.append(p)
            else:
                self.stats["llm_rejected_unsupported"] += 1
        for nl in prop.get("new_relation_types", []):                 # dedupe against the store, status=candidate
            rec, how = self.labels.upsert_or_merge(kind="relation_type", name=nl["name"], description=nl.get("description", ""),
                                                   head_types=nl.get("head_types", []), tail_types=nl.get("tail_types", []), source="llm")
            self.stats[f"label_{how.split('(')[0]}"] += 1
        # ONE rerun with refreshed labels, candidates included
        ent2 = self.labels.search(qv, ch.text, "entity_type", self.cfg.top_k_entity, include_candidates=True, core=self.cfg.core_entities)
        rel2 = self.labels.search(qv, ch.text, "relation_type", self.cfg.top_k_relation, include_candidates=True)
        ents2, triples2, dropped2 = self._extract(ch, ent2, rel2)
        # union with validated LLM triples (mapped onto entity spans)
        merged = list(triples2) or list(triples)
        for p in valid:
            hi, ti = self._ent_index(ents2, p["head"], p["head_type"]), self._ent_index(ents2, p["tail"], p["tail_type"])
            if hi is None or ti is None or hi == ti:
                continue
            rel = self.labels.by_name(p["relation"], "relation_type")
            name = rel.name if rel else p["relation"]
            if any(t.head == hi and t.tail == ti and t.relation == name for t in merged):
                continue
            merged.append(Triple(hi, ti, name, float(p.get("confidence", 0.7)), "llm", p.get("support", "")))
            self.stats["llm_triples_added"] += 1
        q2 = self.score_check(ents2, merged, dropped2)
        return ents2, merged, dropped2, q2["low"]

    @staticmethod
    def _ent_index(ents: list[Ent], text: str, label: str) -> int | None:
        for i, e in enumerate(ents):
            if e.text.lower() == text.lower():
                return i
        for i, e in enumerate(ents):
            if text.lower() in e.text.lower() or e.text.lower() in text.lower():
                return i
        return None

    # =============================================================== verification of uncertain triples (8.8)
    def _verify_band(self, ch, ents, triples, doc) -> list[Triple]:
        lo, hi = self.cfg.review_band
        out = []
        for t in triples:
            if t.source != "gliner" or not (lo <= t.score < hi):
                out.append(t); continue
            h, tl = ents[t.head].text, ents[t.tail].text
            ok = supported_by(ch.text, h, tl) is not None
            verdict = self.reasoner.judge(t.support, h, t.relation, tl) if ok and self.reasoner.can_call() and self.reasoner.name != "offline-rules" else None
            if verdict is None:
                verdict = ok
            if verdict:
                out.append(t); self.stats["band_verified"] += 1
            else:
                self.g.review.append(dict(kind="uncertain_triple", doc=doc.id, chunk=ch.idx, head=h, relation=t.relation,
                                          tail=tl, score=round(t.score, 3), status="open"))
                self.stats["band_to_review"] += 1
        return out

    # =============================================================== commit (resolve + write)
    def _commit(self, doc: Document, ch: Chunk, ents: list[Ent], triples: list[Triple]) -> set:
        g, now = self.g, self._now()
        in_triple = {t.head for t in triples} | {t.tail for t in triples}
        date_tail = {t.tail for t in triples if ents[t.tail].label == "date"}
        # which entities become nodes
        todo = []
        for i, e in enumerate(ents):
            if e.label == "date" and i not in date_tail:
                continue                                     # dates are temporal values, not nodes
            if i not in in_triple and (e.label == "other" or e.score < 0.6):
                continue                                     # drop single low-confidence mentions (8.6)
            todo.append(i)
        ctx = Context(doc.id, ch.text, getattr(self, "_chunk_vec", None) if getattr(self, "_chunk_vec", None) is not None else self.emb.one(ch.text), doc.ts, participants=set(getattr(self, "_participants", {}).get(doc.id, set())))
        mids: dict[int, str] = {}
        order = sorted(todo, key=lambda i: (ents[i].label != "organization", ents[i].start))    # orgs first -> org context
        for i in order:
            e = ents[i]
            a, b = ch.start + e.start, ch.start + e.end
            etype = self._final_type(i, ents, triples)
            text = e.text
            pre = ch.text[max(0, e.start - 6):e.start]
            tm = TITLE_BEFORE.search(pre)
            mid = f"{doc.id}:{a}-{b}:{sha(canon(text), 6)}"
            mids[i] = mid
            m = g.add_mention(mid, doc.id, text, (a, b), f"{doc.id}#{ch.idx}", doc.ts, e.score, etype, ch.text[max(0, e.start - 80):e.end + 80])
            if m["entity_id"] is not None:
                if etype == "organization":
                    ctx.org_ids.add(g.resolve_merged(m["entity_id"]))
                continue                                     # overlap re-detection: idempotent
            ctx.mention_title = tm.group(1).lower() if tm else None
            self.resolver.resolve(mid, text, etype, ctx, now)
            eid = g.mentions[mid]["entity_id"]
            if etype == "organization":
                ctx.org_ids.add(eid)
        fired = set()
        date_ents = [(i, e) for i, e in enumerate(ents) if e.label == "date"]
        for t in triples:
            if t.head not in mids or t.tail not in mids:
                continue
            hid, tid = g.mentions[mids[t.head]]["entity_id"], g.mentions[mids[t.tail]]["entity_id"]
            if hid == tid:
                continue
            valid, cue = self._temporal(ch, ents, t, date_ents, doc)
            act, edge = write_fact(g, self.labels, hid, tid, t.relation, t.score, mids[t.head], now, valid, cue, doc.ts, t.source)
            if t.support:
                edge["support"] = t.support[:200]
            self.stats[f"fact_{act}"] += 1
            self.labels.update_usage(t.relation, "relation_type", t.score)
            fired.add(t.relation)
        for i in todo:
            self.labels.update_usage(ents[i].label, "entity_type", ents[i].score)
        return fired

    def _final_type(self, i, ents, triples) -> str:
        """Retype 'other' from relation constraints when unambiguous (12.2 'other' label)."""
        e = ents[i]
        if e.label != "other":
            return e.label
        for t in triples:
            rec = self.labels.by_name(t.relation, "relation_type")
            if not rec:
                continue
            types = rec.head_types if t.head == i else rec.tail_types if t.tail == i else None
            if types:
                cand = [x for x in types if x != "other"]
                if len(cand) == 1:
                    return cand[0]
        return "other"

    def _temporal(self, ch: Chunk, ents, t: Triple, date_ents, doc: Document):
        """14.7: find a date in the same sentence, resolve it against the doc date, decide start/end by cue words."""
        h, tl = ents[t.head], ents[t.tail]
        if tl.label == "date":
            return None, None
        sent = sentence_of(ch.text, min(h.start, tl.start), max(h.end, tl.end))
        if not sent:
            return None, None
        best = None
        for i, d in date_ents:
            if sent[0] <= d.start and d.end <= sent[1]:
                dist = min(abs(d.start - h.end), abs(d.start - tl.end))
                if best is None or dist < best[0]:
                    best = (dist, d)
        cue_sent = sent[2]
        if best is None:
            cue = "end" if re.search(r"\b(left|resigned|quit|stepped down|terminated)\b", cue_sent, re.I) else None
            return None, cue
        d = best[1]
        parsed = parse_date(d.text, doc.ts)
        cue = date_cue(cue_sent, d.text)
        if cue:                       # the cue verb must govern THIS tail: no other same-type entity between verb and tail
            from .temporal import END_CUES, START_CUES
            words = "|".join(END_CUES if cue == "end" else START_CUES)
            vm = [m for m in re.finditer(rf"\b({words})\b", cue_sent, re.I)]
            vpos = [sent[0] + m.start() for m in vm if sent[0] + m.start() < tl.start]
            if not vpos or any(e is not tl and e.label == tl.label and vpos[-1] <= e.start < tl.start for e in ents):
                cue, parsed = None, None
        rec = self.labels.by_name(t.relation, "relation_type")
        if rec and rec.functional and cue is None:
            return None, None          # state relations (works at...) need an explicit start/end cue to use a nearby date
        return (parsed, cue)
