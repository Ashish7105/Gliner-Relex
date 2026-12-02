"""Evolving entity profiles (guide section 13.10): template-first summaries rebuilt in batches from current facts."""
from __future__ import annotations

from .graph import Graph, is_current
from .util import Embedder


def render_summary(g: Graph, e: dict) -> str:
    facts = []
    for r in sorted(g.rels_of(e["id"]), key=lambda r: -r.get("confidence", 0)):
        if not is_current(r):
            continue
        if r["head"] == e["id"]:
            facts.append((r["type"], g.entities[r["tail"]]["name"]))
        else:
            facts.append((f"<-{r['type']}", g.entities[r["head"]]["name"]))
    facts = facts[:15]
    parts = [f"{e['name']} ({e['type']})."]
    org = next((n for t, n in facts if t == "works at"), None)
    role = next((n for t, n in facts if t == "has role"), e.get("role"))
    if role:
        parts.append(f"{role.capitalize()}" + (f" at {org}." if org else "."))
    elif org:
        parts.append(f"Works at {org}.")
    rest = [(f"{n} {t[2:]} it" if t.startswith("<-") else f"{t} {n}") for t, n in facts if t not in ("works at", "has role")]
    if rest:
        parts.append("Facts: " + "; ".join(rest) + ".")
    ndocs = len({m["doc_id"] for m in g.mentions_of(e["id"])})
    if ndocs:
        parts.append(f"Appears in {ndocs} document(s).")
    return " ".join(parts)


def refresh_summaries(g: Graph, emb: Embedder, now: str, min_pending: int = 3, force: bool = False) -> int:
    """Batch job: entities with pending_changes >= N get a rebuilt summary + embedding, version + 1, counter reset."""
    todo = [e for e in g.live_entities() if force or e.get("pending_changes", 0) >= min_pending
            or (e["status"] == "active" and e.get("summary_version", 0) == 0 and e.get("pending_changes", 0) > 0)]
    if not todo:
        return 0
    texts = [render_summary(g, e) for e in todo]
    vecs = emb.encode(texts)
    for e, t, v in zip(todo, texts, vecs):
        e["summary"], e["embedding"] = t, v
        e["summary_version"] = e.get("summary_version", 0) + 1
        e["summary_updated_at"] = now
        e["pending_changes"] = 0
        parts = [r for r in g.rels_of(e["id"], direction="out") if r["type"] == "has role" and is_current(r)]
        if parts:
            e["role"] = g.entities[parts[0]["tail"]]["name"]
    return len(todo)
