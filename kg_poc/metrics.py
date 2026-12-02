"""Measurement (guide sections 8.9, 12.10, 13.13, 15.12) and per-relation threshold tuning (8.3)."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .graph import Graph, is_active
from .util import canon


def graph_metrics(g: Graph, labels=None, healer=None) -> dict:
    live = [e for e in g.live_entities() if e["status"] == "active"]
    sem_orphans = g.orphans(include_isolated_ok=True)
    # provenance orphans: no mention at all (a different, worse defect)
    no_prov = [e for e in live if not g.mentions_of(e["id"])]
    full_alias = defaultdict(set)
    for norm, lst in g.aliases.items():
        for a in lst:
            if a["kind"] == "full" and g.entities[a["entity_id"]]["status"] == "active":
                full_alias[(norm, g.entities[a["entity_id"]]["type"])].add(a["entity_id"])
    dup_entities = {x for s in full_alias.values() if len(s) > 1 for x in s}
    open_review = [r for r in g.review if r["status"] == "open"]
    m = dict(
        entities=len(live), merged_entities=len(g.entities) - len(live), mentions=len(g.mentions), documents=len(g.documents),
        active_facts=sum(1 for r in g.rels.values() if is_active(r)),
        current_facts=sum(1 for r in g.rels.values() if is_active(r) and r.get("valid_till") is None),
        closed_facts=sum(1 for r in g.rels.values() if is_active(r) and r.get("valid_till")),
        quarantined=sum(1 for r in g.rels.values() if r.get("status") == "quarantined"),
        retracted=sum(1 for r in g.rels.values() if r.get("status") == "retracted"),
        orphan_rate=round(len(sem_orphans) / max(len(live), 1), 3),
        orphans=[e["name"] for e in sem_orphans],
        provenance_orphans=len(no_prov),
        duplicate_rate=round(len(dup_entities) / max(len(live), 1), 3),
        possible_same_as_pending=sum(1 for p in g.possible if p["status"] == "pending"),
        review_queue_size=len(open_review),
        changesets=len(g.changesets),
    )
    if labels is not None:
        recs = [r for r in labels.records.values() if r.kind == "relation_type" and r.status != "deprecated"]
        m["label_duplicate_pairs"] = len(labels.near_duplicates(0.93))
        m["labels_by_status"] = dict(Counter(r.status for r in labels.records.values()))
        m["relation_labels"] = len(recs)
    if healer is not None:
        n = sum(healer.applied.values())
        m["undo_rate"] = round(healer.undone / n, 3) if n else 0.0
        m["healer_paused"] = healer.paused
        m["open_issues"] = sum(1 for i in g.issues.values() if i["status"] in ("open", "in_review"))
    return m


# ------------------------------------------------------------------ gold evaluation
def _match(pred: str, gold: str) -> bool:
    p, q = canon(pred), canon(gold)
    return p == q or (q in p.split()) or (p in q.split()) or q in p


def predicted_triples(g: Graph) -> list[tuple]:
    return [(g.entities[g.resolve_merged(r["head"])]["name"], r["type"], g.entities[g.resolve_merged(r["tail"])]["name"])
            for r in g.rels.values() if is_active(r) and r.get("extractor") != "header"]


def evaluate_triples(pred: list[tuple], gold: list[list]) -> dict:
    used, tp = set(), 0
    for h, r, t in pred:
        for i, (gh, gr, gt) in enumerate(gold):
            if i not in used and r == gr and _match(h, gh) and _match(t, gt):
                used.add(i); tp += 1; break
    fp, fn = len(pred) - tp, len(gold) - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=round(p, 3), recall=round(rc, 3), f1=round(2 * p * rc / (p + rc), 3) if p + rc else 0.0)


def evaluate_resolution(g: Graph, gold_clusters: list[dict]) -> dict:
    """False-merge rate (most damaging) and fragmentation on labelled mentions. A mention is found by doc + surface text."""
    pts = []
    for c in gold_clusters:
        for doc, surface in c["mentions"]:
            hits = [m for m in g.mentions.values() if m["doc_id"] == doc and canon(m["text"]) == canon(surface) and m["entity_id"]]
            for m in hits[:1]:
                pts.append((c["id"], g.resolve_merged(m["entity_id"])))
    fm = fr = pairs = 0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            pairs += 1
            same_gold, same_pred = pts[i][0] == pts[j][0], pts[i][1] == pts[j][1]
            fm += same_pred and not same_gold
            fr += same_gold and not same_pred
    return dict(labelled_mentions=len(pts), pairs=pairs, false_merge_pairs=fm, false_merge_rate=round(fm / pairs, 4) if pairs else 0.0,
                split_pairs=fr, fragmentation_rate=round(fr / pairs, 4) if pairs else 0.0)


def tune_thresholds(raw: list[dict], gold: list[list], grid=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> dict:
    """Per-relation threshold by F1 on a labelled sample (8.3). `raw` = every candidate triple with its score."""
    out = {}
    for rel in sorted({r["relation"] for r in raw}):
        cands = [r for r in raw if r["relation"] == rel]
        g_rel = [x for x in gold if x[1] == rel]
        best = (-1.0, 0.6)
        for thr in grid:
            keep = [(c["head"], rel, c["tail"]) for c in cands if c["score"] >= thr]
            f1 = evaluate_triples(keep, g_rel)["f1"]
            if f1 > best[0]:
                best = (f1, thr)
        out[rel] = dict(threshold=best[1], f1=round(best[0], 3), gold=len(g_rel), candidates=len(cands))
    return out


def load_gold(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
