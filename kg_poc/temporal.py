"""Bitemporal facts (guide section 14) and write-time healing (section 15.4, top table).

valid_from / valid_till = real-world clock; created_at / updated_at = system clock.
Rules implemented: never overwrite (close with valid_till), unknown stays unknown, precision recorded, retraction is
not termination, repeated evidence updates instead of duplicating, functional relations close the previous value
only when the new fact is later (out-of-order guard), contradictions are quarantined, ISO strings everywhere.
"""
from __future__ import annotations

import copy
import re
from datetime import date, datetime, timedelta

from .graph import Graph, is_active, is_current
from .util import new_id, now_iso

MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
WEEKDAYS = {d: i for i, d in enumerate(["mon", "tue", "wed", "thu", "fri", "sat", "sun"])}
START_CUES = ("joined", "since", "from", "started", "begins", "beginning", "effective", "appointed", "onboarded")
END_CUES = ("left", "until", "till", "ended", "resigned", "terminated", "stepped down", "quit", "exited")


def _ref(ref_iso: str) -> date:
    return datetime.strptime(ref_iso[:10], "%Y-%m-%d").date()


def parse_date(text: str, ref_iso: str) -> dict | None:
    """Return {date, precision, basis} or None. Relative dates are resolved against the document date (14.7)."""
    t = text.strip().lower().rstrip(".,")
    ref = _ref(ref_iso)
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        return dict(date=t, precision="day", basis="stated")
    m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]{3})[a-z]*\.?(?:,?\s+(\d{4}))?", t) or \
        re.fullmatch(r"([a-z]{3})[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?", t)
    if m:
        a, b, y = m.groups()
        day, mon = (int(a), b) if a.isdigit() else (int(b), a)
        if mon[:3] in MONTHS:
            year = int(y) if y else ref.year
            try:
                d = date(year, MONTHS[mon[:3]], day)
            except ValueError:
                return None
            if not y and d > ref + timedelta(days=60):
                d = d.replace(year=year - 1)
            return dict(date=d.isoformat(), precision="day", basis="stated" if y else "resolved")
    m = re.fullmatch(r"([a-z]{3})[a-z]*\.?,?\s+(\d{4})", t)
    if m and m.group(1) in MONTHS:
        return dict(date=f"{m.group(2)}-{MONTHS[m.group(1)]:02d}-01", precision="month", basis="stated")
    if re.fullmatch(r"(19|20)\d{2}", t):
        return dict(date=f"{t}-01-01", precision="year", basis="stated")
    if t in ("today", "now"):
        return dict(date=ref.isoformat(), precision="day", basis="resolved")
    if t == "yesterday":
        return dict(date=(ref - timedelta(days=1)).isoformat(), precision="day", basis="resolved")
    if t == "tomorrow":
        return dict(date=(ref + timedelta(days=1)).isoformat(), precision="day", basis="resolved")
    if t in ("last week",):
        return dict(date=(ref - timedelta(days=7)).isoformat(), precision="day", basis="resolved")
    if t in ("next week",):
        return dict(date=(ref + timedelta(days=7)).isoformat(), precision="day", basis="resolved")
    m = re.fullmatch(r"(?:(next|last|this|from)\s+)?(mon|tue|wed|thu|fri|sat|sun)[a-z]*", t)
    if m:
        wd = WEEKDAYS[m.group(2)]
        delta = (wd - ref.weekday()) % 7
        d = ref - timedelta(days=(ref.weekday() - wd) % 7 or 7) if m.group(1) == "last" else ref + timedelta(days=delta or 7)
        return dict(date=d.isoformat(), precision="day", basis="resolved")
    return None


def date_cue(sentence: str, date_text: str) -> str | None:
    """Simple rule-based start/end detection (14.7); anything unclear returns None -> LLM fallback."""
    s = sentence.lower()
    i = s.find(date_text.lower())
    window = s[max(0, i - 45): i] if i >= 0 else s
    for cue in END_CUES:
        if re.search(rf"\b{cue}\b", window):
            return "end"
    for cue in START_CUES:
        if re.search(rf"\b{cue}\b", window):
            return "start"
    for cue in END_CUES:
        if re.search(rf"\b{cue}\b", s):
            return "end"
    for cue in START_CUES[:1] + ("started", "appointed", "onboarded"):
        if re.search(rf"\b{cue}\b", s):
            return "start"
    return None


# ---------------------------------------------------------------------------- change log
def log_change(g: Graph, action: str, actor: str, reason: str, before, after, confidence: float, evidence=(), status="applied") -> dict:
    cs = dict(id=new_id("cs"), action=action, actor=actor, reason=reason, before=before, after=after,
              confidence=round(confidence, 3), evidence=list(evidence), created_at=now_iso(), status=status)
    g.changesets.append(cs)
    return cs


# ---------------------------------------------------------------------------- fact writing
def write_fact(g: Graph, labels, head: str, tail: str, rel_type: str, score: float, mention_id: str, now: str,
               valid: dict | None = None, cue: str | None = None, doc_ts: str | None = None, extractor: str = "gliner") -> tuple[str, dict]:
    """Write-time healer. Returns (action, edge) with action in
    added | evidence | closed | closed_new | historic | quarantined."""
    lab = labels.by_name(rel_type, "relation_type") if labels else None
    functional = bool(lab and lab.functional)
    incompatible = {x.lower() for x in (lab.incompatible_with if lab else [])}
    vdate = valid["date"] if valid else None

    # --- termination ("left Docfyn on 31 Oct") ---
    if cue == "end":
        cur = [r for r in g.rels_of(head, direction="out") if r["type"] == rel_type and r["tail"] == tail and is_current(r)]
        end = vdate or (doc_ts[:10] if doc_ts else None)
        if cur:
            r = cur[0]
            if r.get("valid_from") and end and end < r["valid_from"]:   # out-of-order guard (rule 7)
                r["updated_at"] = now
                return "evidence", r
            before = copy.deepcopy(r)
            r.update(valid_till=end, updated_at=now, ended_by=mention_id)
            r["sources"].append(mention_id)
            log_change(g, "close_fact", "write_time", f"termination cue in {mention_id}", before, copy.deepcopy(r), score, [mention_id])
            return "closed", r
        for r in g.rels_of(head, direction="out"):
            if r["type"] == rel_type and r["tail"] == tail and r.get("valid_till") and is_active(r):
                if mention_id not in r["sources"]:
                    r["sources"].append(mention_id); r["evidence_count"] += 1
                if end and vdate and end < r["valid_till"] and (r.get("valid_from") is None or r["valid_from"] <= end):
                    before = copy.deepcopy(r)          # an explicit end date refines an estimated/derived one
                    r.update(valid_till=end, updated_at=now, ended_by=mention_id)
                    log_change(g, "close_fact", "write_time", "explicit end date refines closed fact", before, copy.deepcopy(r), score, [mention_id])
                return "evidence", r
        r = g.add_rel(head, tail, type=rel_type, status="active", valid_from=None, valid_from_basis="unknown",
                      valid_from_precision=None, valid_till=end, created_at=now, updated_at=now, confidence=score,
                      sources=[mention_id], evidence_count=1, ended_by=mention_id, extractor=extractor)
        return "closed_new", r

    # --- same current fact again: evidence, not duplicate (rule 5) ---
    for r in g.rels_of(head, direction="out"):
        if r["type"] == rel_type and r["tail"] == tail and r.get("valid_till") is None and r.get("status") in ("active", "quarantined"):
            if mention_id not in r["sources"]:
                r["sources"].append(mention_id)
                r["evidence_count"] += 1
            r["confidence"] = max(r["confidence"], score)
            r["updated_at"] = now
            if valid and valid["basis"] == "stated" and r.get("valid_from_basis") in ("unknown", "document_date", "resolved"):
                r.update(valid_from=valid["date"], valid_from_basis="stated", valid_from_precision=valid["precision"])
            return "evidence", r

    # --- out-of-order evidence for a fact that was already closed: it WAS true then, so it is evidence, not a new fact ---
    probe = vdate or (doc_ts[:10] if doc_ts else None)
    if probe:
        for r in g.rels_of(head, direction="out"):
            if r["type"] == rel_type and r["tail"] == tail and is_active(r) and r.get("valid_till") and                     (r.get("valid_from") is None or r["valid_from"] <= probe) and probe <= r["valid_till"]:
                if mention_id not in r["sources"]:
                    r["sources"].append(mention_id); r["evidence_count"] += 1
                r["updated_at"] = now
                return "evidence", r

    basis, precision = "unknown", None
    valid_from = None
    if valid:
        valid_from, basis, precision = valid["date"], valid["basis"], valid["precision"]
    elif doc_ts and g_use_doc_date(g):
        valid_from, basis, precision = doc_ts[:10], "document_date", "day"

    props = dict(type=rel_type, status="active", valid_from=valid_from, valid_from_basis=basis,
                 valid_from_precision=precision, valid_till=None, created_at=now, updated_at=now, confidence=score,
                 sources=[mention_id], evidence_count=1, extractor=extractor)

    # --- contradiction: incompatible relation on same pair -> quarantine both (never guess, 15.5) ---
    if incompatible:
        clash = [r for r in g.rels_of(head, direction="out") if r["tail"] == tail and r["type"].lower() in incompatible and is_current(r)]
        if clash:
            props["status"] = "quarantined"
            new = g.add_rel(head, tail, **props)
            for r in clash:
                before = copy.deepcopy(r)
                r["status"] = "quarantined"; r["updated_at"] = now
                log_change(g, "quarantine", "write_time", f"contradicts {rel_type}", before, copy.deepcopy(r), 0.9, [mention_id])
            return "quarantined", new

    # --- functional relation: close older value if the new fact is later (rule 6/7) ---
    if functional:
        for r in g.rels_of(head, direction="out"):
            if r["type"] != rel_type or r["tail"] == tail or not is_current(r):
                continue
            old_vf = r.get("valid_from")
            # an estimated (document) date must never close a real fact, nor be closed by one
            explicit = basis in ("stated", "resolved") and r.get("valid_from_basis") in ("stated", "resolved", "unknown", None)
            if valid_from and explicit and (old_vf is None or old_vf < valid_from):
                before = copy.deepcopy(r)
                r.update(valid_till=valid_from, updated_at=now, ended_by=mention_id)
                log_change(g, "close_fact", "write_time", f"functional '{rel_type}' superseded", before, copy.deepcopy(r), 0.85, [mention_id])
            elif valid_from and explicit and old_vf and valid_from < old_vf:      # late-arriving older fact -> history only
                props["valid_till"] = old_vf
                return "historic", g.add_rel(head, tail, **props)
    return "added", g.add_rel(head, tail, **props)


def g_use_doc_date(g: Graph) -> bool:
    return getattr(g, "use_doc_date", True)


# ---------------------------------------------------------------------------- reading through time (14.6)
def facts_now(g: Graph, entity_id: str):
    return [r for r in g.rels_of(entity_id) if is_current(r)]


def facts_valid_on(g: Graph, entity_id: str, d: str):
    return [r for r in g.rels_of(entity_id)
            if (r.get("valid_from") is None or r["valid_from"] <= d) and (r.get("valid_till") is None or r["valid_till"] > d)]


def facts_known_on(g: Graph, entity_id: str, d: str):
    return [r for r in g.rels_of(entity_id, active_only=False) if r["created_at"][:10] <= d]


# ---------------------------------------------------------------------------- rule-based date finder (14.7)
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
DATE_RX = re.compile(
    r"(?<![\w])(?:\d{4}-\d{2}-\d{2}|\d{1,2}(?:st|nd|rd|th)?\s+" + _MON + r"(?:,?\s+\d{4})?"
    r"|" + _MON + r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?|" + _MON + r"\s+\d{4}|yesterday|tomorrow|last week|next week)(?![\w])", re.I)


def find_dates(text: str):
    """Simple cases are rule-based; GLiNER's own 'date' entities are kept and these only fill the gaps."""
    return [(m.start(), m.end(), m.group(0)) for m in DATE_RX.finditer(text)]
