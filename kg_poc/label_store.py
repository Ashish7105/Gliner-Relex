"""Vector store of entity types / relation types (guide section 12.3 - 12.7).

Record fields follow 12.3. Retrieval is hybrid (embedding + keyword, 12.4), only seed/approved labels are
returned by default, candidates only on the LLM-fallback rerun (12.6). New labels are deduped against the
store before insertion (12.2 / 12.8 synonym explosion). The store can be snapshotted (12.6 versioning).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .util import Embedder, canon, now_iso


@dataclass
class LabelRecord:
    id: str
    kind: str                      # entity_type | relation_type
    name: str
    description: str
    aliases: list = field(default_factory=list)
    examples: list = field(default_factory=list)
    head_types: list = field(default_factory=list)   # relation only
    tail_types: list = field(default_factory=list)
    functional: bool = False       # single-valued relation (14.3 rule 6)
    incompatible_with: list = field(default_factory=list)   # contradictory relation names (15.5)
    source: str = "user"           # wikidata | schema_org | llm | user
    status: str = "seed"           # seed | candidate | approved | deprecated
    usage_count: int = 0
    fired_count: int = 0
    retrieved_count: int = 0
    avg_score: float = 0.0
    created_at: str = ""
    updated_at: str = ""
    embedding: list | None = None

    def text(self) -> str:
        return " | ".join([self.name, self.description, " ".join(self.aliases), " ".join(self.examples)])


def _seed() -> list[dict]:
    E = lambda n, d, ex, src="user", al=(): dict(kind="entity_type", name=n, description=d, examples=list(ex), source=src, aliases=list(al))
    R = lambda n, d, ex, h, t, src="user", al=(), fn=False, inc=(): dict(
        kind="relation_type", name=n, description=d, examples=list(ex), head_types=list(h), tail_types=list(t),
        source=src, aliases=list(al), functional=fn, incompatible_with=list(inc))
    return [
        # ---- entity types: your own domain list first (12.7), then a small public slice ----
        E("person", "A human being, usually named", ["Priya confirmed the schedule.", "Dr Rao joined the call."], al=["individual", "employee", "doctor"]),
        E("organization", "A company, hospital, agency or institution", ["Docfyn is a healthcare startup.", "Heritage Hospitals approved it."], al=["company", "hospital", "agency"]),
        E("location", "A place, city, building or facility", ["The clinic is in Hyderabad."], al=["city", "place", "facility"]),
        E("date", "A calendar date or time expression", ["The meeting is on 12 Nov."], al=["time"]),
        E("product", "A product, service, tool or software", ["Google Ads is used for campaigns."], "schema_org", al=["service", "tool"]),
        E("event", "A meeting, surgery, launch or other happening", ["The OT schedule review meeting."], "schema_org", al=["meeting"]),
        E("budget", "A sum of money allocated for something", ["The Google Ads budget is 5 lakh."], al=["funds"]),
        E("campaign", "A marketing or outreach campaign", ["The NABH awareness campaign."], al=["promotion"]),
        E("document", "A file, report, invoice or contract", ["The invoice was attached."], "schema_org", al=["invoice", "report", "contract"]),
        E("role", "A job title or professional specialty", ["Cardiologist", "Head of Finance"], "wikidata", al=["job title", "position"]),
        # ---- relation types ----
        R("works at", "Person is employed by an organization", ["Priya works at Docfyn.", "Amit is employed by Heritage Hospitals."],
          ["person"], ["organization"], "wikidata", al=["employed by", "works for", "joined"], fn=True),
        R("approved", "Someone or some organization approved or sanctioned something", ["Heritage Hospitals approved the budget."],
          ["person", "organization"], ["budget", "campaign", "document", "event", "product", "other"], al=["signed off", "sanctioned"], inc=["rejected"]),
        R("located in", "Entity is physically located in a place", ["The clinic is located in Hyderabad."],
          ["organization", "event", "person", "location"], ["location"], "wikidata", al=["based in", "situated in"], fn=True),
        R("sent to", "A message or document was sent to a person or organization", ["Priya sent the invoice to Amit."],
          ["person", "organization", "document"], ["person", "organization"], "schema_org", al=["emailed", "forwarded to"]),
        R("scheduled for", "An event or task is scheduled for a date or place", ["The OT review is scheduled for Monday."],
          ["event", "other"], ["date", "location"], al=["planned for", "due on"]),
        R("reports to", "Person reports to another person (manager)", ["Priya reports to Amit."],
          ["person"], ["person"], "wikidata", al=["managed by"], fn=True),
        R("manages", "Person manages a team, project, campaign or budget", ["Sunita manages the finance team."],
          ["person"], ["organization", "campaign", "budget", "event", "other"], al=["leads", "heads", "owns"]),
        R("confirmed", "Person confirmed a fact, booking or decision", ["Priya confirmed the booking."],
          ["person", "organization"], ["event", "budget", "document", "campaign", "other"], al=["verified"]),
        R("has role", "Person holds a job title or specialty", ["Amit Rao is a cardiologist.", "Sunita is Head of Finance."],
          ["person"], ["role", "other"], "wikidata", al=["is a", "serves as", "works as"], fn=True),
        R("rejected", "Someone or some organization rejected or declined something", ["Heritage Hospitals rejected the proposal."],
          ["person", "organization"], ["budget", "campaign", "document", "event", "product", "other"], al=["declined", "turned down"], inc=["approved"]),
    ]


class LabelStore:
    def __init__(self, embedder: Embedder, cfg=None, seed: bool = True):
        self.emb = embedder
        self.cfg = cfg
        self.records: dict[str, LabelRecord] = {}
        self._mat: np.ndarray | None = None
        self._ids: list[str] = []
        self.version = 0
        self.log: list[dict] = []          # retrieved vs fired (12.4 step 5)
        if seed:
            for i, s in enumerate(_seed()):
                self.add(**s, id=f"{'ent' if s['kind'] == 'entity_type' else 'rel'}_{i:04d}", status="seed")
            self._reindex()

    # ---------------- basic ops ----------------
    def add(self, *, kind, name, description="", aliases=(), examples=(), head_types=(), tail_types=(), functional=False,
            incompatible_with=(), source="llm", status="candidate", id=None) -> LabelRecord:
        ts = now_iso()
        rid = id or f"{'ent' if kind == 'entity_type' else 'rel'}_{len(self.records):04d}"
        rec = LabelRecord(rid, kind, name, description or name, list(aliases), list(examples), list(head_types),
                          list(tail_types), functional, list(incompatible_with), source, status, created_at=ts, updated_at=ts)
        self.records[rid] = rec
        self._mat = None
        return rec

    def _reindex(self):
        recs = list(self.records.values())
        missing = [r for r in recs if r.embedding is None]
        if missing:
            vecs = self.emb.encode([r.text() for r in missing])
            for r, v in zip(missing, vecs):
                r.embedding = v.tolist()
        self._ids = [r.id for r in recs]
        self._mat = np.asarray([r.embedding for r in recs], dtype=np.float32) if recs else np.zeros((0, self.emb.dim))

    def by_name(self, name: str, kind: str | None = None) -> LabelRecord | None:
        n = canon(name)
        for r in self.records.values():
            if kind and r.kind != kind:
                continue
            if canon(r.name) == n or n in {canon(a) for a in r.aliases}:
                return r
        return None

    # ---------------- retrieval (12.4) ----------------
    def search(self, query_vec: np.ndarray, query_text: str, kind: str, k: int, include_candidates: bool = False,
               core: tuple = ()) -> list[LabelRecord]:
        if self._mat is None:
            self._reindex()
        ok_status = {"seed", "approved"} | ({"candidate"} if include_candidates else set())
        sims = self._mat @ query_vec if len(self._ids) else np.zeros(0)
        q_tokens = set(re.findall(r"\w+", query_text.lower()))
        scored = []
        for i, rid in enumerate(self._ids):
            r = self.records[rid]
            if r.kind != kind or r.status not in ok_status:
                continue
            # hybrid: keyword hit on name/aliases/examples catches acronyms embeddings miss (GST, NABH)
            kws = set(re.findall(r"\w+", " ".join([r.name] + r.aliases).lower()))
            kw = len(q_tokens & kws) / max(len(kws), 1)
            scored.append((0.8 * float(sims[i]) + 0.2 * kw, r))
        scored.sort(key=lambda x: -x[0])
        out = [r for _, r in scored[:k]]
        for c in core:
            rec = self.by_name(c, kind)
            if rec and rec not in out:
                out.append(rec)
        for r in out:
            r.retrieved_count += 1
        return out

    # ---------------- upsert/merge (12.2, 12.8) ----------------
    def upsert_or_merge(self, *, kind, name, description="", head_types=(), tail_types=(), examples=(), source="llm"):
        """Insert a new candidate unless it is a synonym of an existing label (then add as alias)."""
        existing = self.by_name(name, kind)
        if existing:
            return existing, "exists"
        v = self.emb.one(f"{name} | {description}")
        if self._mat is None:
            self._reindex()
        thr = getattr(self.cfg, "label_merge_similarity", 0.86)
        best, best_sim = None, 0.0
        for i, rid in enumerate(self._ids):
            r = self.records[rid]
            if r.kind != kind or r.status == "deprecated":
                continue
            s = float(self._mat[i] @ v)
            if s > best_sim:
                best, best_sim = r, s
        if best is not None and best_sim >= thr:
            best.aliases.append(name)
            best.updated_at = now_iso()
            best.embedding = None
            self._mat = None
            return best, f"merged(sim={best_sim:.2f})"
        rec = self.add(kind=kind, name=name, description=description, head_types=head_types, tail_types=tail_types,
                       examples=examples, source=source, status="candidate")
        self._reindex()
        return rec, "inserted"

    # ---------------- lifecycle (12.6) ----------------
    def update_usage(self, name: str, kind: str, score: float | None):
        r = self.by_name(name, kind)
        if not r:
            return
        r.usage_count += 1
        if score is not None:
            r.fired_count += 1
            r.avg_score = r.avg_score + (score - r.avg_score) / r.fired_count
        r.updated_at = now_iso()

    def lifecycle(self, chunks_seen: int) -> dict:
        """Promote good candidates, deprecate dead/low ones."""
        c = self.cfg
        promoted, deprecated = [], []
        for r in self.records.values():
            if r.status == "candidate" and r.fired_count >= c.promote_after_uses and r.avg_score >= c.promote_min_avg_score:
                r.status = "approved"; promoted.append(r.name)
            elif r.status in ("candidate", "approved") and r.retrieved_count >= 20 and r.fired_count == 0:
                r.status = "deprecated"; deprecated.append(r.name)
        return {"promoted": promoted, "deprecated": deprecated}

    def near_duplicates(self, thr: float = 0.9) -> list[tuple[str, str, float]]:
        if self._mat is None:
            self._reindex()
        out = []
        for i in range(len(self._ids)):
            for j in range(i + 1, len(self._ids)):
                a, b = self.records[self._ids[i]], self.records[self._ids[j]]
                if a.kind == b.kind and "deprecated" not in (a.status, b.status):
                    s = float(self._mat[i] @ self._mat[j])
                    if s >= thr:
                        out.append((a.name, b.name, s))
        return out

    def merge_labels(self, keep: str, drop: str, kind: str = "relation_type"):
        k, d = self.by_name(keep, kind), self.by_name(drop, kind)
        if not k or not d or k is d:
            return False
        k.aliases += [d.name] + d.aliases
        d.status = "deprecated"
        k.embedding = None; self._mat = None
        return True

    # ---------------- persistence / snapshots (12.6) ----------------
    def snapshot(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        self.version += 1
        p = directory / f"label_store_v{self.version:03d}.json"
        p.write_text(json.dumps([{**asdict(r), "embedding": None} for r in self.records.values()], indent=1), encoding="utf-8")
        return p

    def names(self, recs: list[LabelRecord]) -> list[str]:
        seen, out = set(), []
        for r in recs:
            if r.name not in seen:
                seen.add(r.name); out.append(r.name)
        return out
