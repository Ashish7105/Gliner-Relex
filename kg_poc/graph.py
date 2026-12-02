"""In-memory labelled-property graph that mirrors the Memgraph model of guide section 13.3 / 15.7.

Nodes: Document, Mention, Entity, Alias, Issue, ChangeSet.  Edges: HAS_MENTION, RESOLVES_TO, ALIAS_OF, REL,
POSSIBLE_SAME_AS.  Everything is plain dicts so the graph can be deep-copied (error-injection test, 15.12),
dumped to JSON, exported as Cypher (Memgraph) or Turtle/RDF-star.
"""
from __future__ import annotations

import json
from pathlib import Path

from .util import new_id, now_iso

MEMGRAPH_SCHEMA = """\
CREATE CONSTRAINT ON (e:Entity) ASSERT e.id IS UNIQUE;
CREATE INDEX ON :Entity(id);
CREATE INDEX ON :Entity(type);
CREATE CONSTRAINT ON (m:Mention) ASSERT m.id IS UNIQUE;
CREATE INDEX ON :Mention(id);
CREATE CONSTRAINT ON (d:Document) ASSERT d.id IS UNIQUE;
CREATE INDEX ON :Document(id);
CREATE CONSTRAINT ON (a:Alias) ASSERT a.norm IS UNIQUE;
CREATE INDEX ON :Alias(norm);
CREATE EDGE INDEX ON :REL(type);
CREATE EDGE INDEX ON :REL(valid_till);
CREATE VECTOR INDEX entity_profile ON :Entity(embedding) WITH CONFIG {"dimension": %d, "capacity": 100000, "metric": "cos"};
CREATE CONSTRAINT ON (i:Issue) ASSERT i.key IS UNIQUE;
CREATE INDEX ON :Issue(key);
CREATE INDEX ON :Issue(status);
CREATE CONSTRAINT ON (c:ChangeSet) ASSERT c.id IS UNIQUE;
CREATE INDEX ON :ChangeSet(id);
"""


def is_active(r: dict) -> bool:
    return r.get("status", "active") == "active"


def is_current(r: dict) -> bool:
    return r.get("valid_till") is None and is_active(r)


class Graph:
    def __init__(self):
        self.documents: dict[str, dict] = {}
        self.mentions: dict[str, dict] = {}
        self.entities: dict[str, dict] = {}
        self.aliases: dict[str, list[dict]] = {}          # norm -> [{entity_id, kind}]
        self.rels: dict[int, dict] = {}
        self.possible: list[dict] = []
        self.changesets: list[dict] = []
        self.review: list[dict] = []                      # human review queue (13.7, 15.10)
        self.issues: dict[str, dict] = {}                 # (:Issue {key,...}) deduplicated by key (15.8)
        self.use_doc_date = True
        self._rel_seq = 0
        # lookup indexes (pure accelerators: results are identical to the full scans they replace).
        # Built lazily, kept current by add_rel / resolve_mention / create_entity / rename, and dropped by invalidate()
        # wherever code rewrites heads, tails, mention links, entity types or names in bulk (healer merge/split/undo).
        self.use_index = True
        self._ix: dict | None = None
        self._fz: dict | None = None

    def invalidate(self) -> None:
        self._ix = None
        self._fz = None

    def _index(self) -> dict:
        if self._ix is None:
            rel_by_ent: dict[str, list[int]] = {}
            for r in self.rels.values():
                rel_by_ent.setdefault(r["head"], []).append(r["id"])
                if r["tail"] != r["head"]:
                    rel_by_ent.setdefault(r["tail"], []).append(r["id"])
            doc_ents: dict[str, set] = {}
            men_by_ent: dict[str, list[str]] = {}
            for m in self.mentions.values():
                if m["entity_id"]:
                    doc_ents.setdefault(m["doc_id"], set()).add(m["entity_id"])
                    men_by_ent.setdefault(m["entity_id"], []).append(m["id"])
            self._ix = dict(rel=rel_by_ent, doc=doc_ents, men=men_by_ent)
        return self._ix

    # ------------------------------------------------------------ documents / mentions
    def add_document(self, doc) -> None:
        self.documents[doc.id] = dict(id=doc.id, source=doc.source, sender=doc.sender.name if doc.sender else None,
                                      ts=doc.ts, subject=getattr(doc, "subject", ""), tables=len(doc.tables))

    def add_mention(self, mid: str, doc_id: str, text: str, span: tuple, chunk_id: str, ts: str, score: float,
                    etype: str, context: str) -> dict:
        m = self.mentions.get(mid)
        if m is None:
            m = dict(id=mid, doc_id=doc_id, text=text, span=list(span), chunk_id=chunk_id, ts=ts, score=score,
                     etype=etype, context=context, entity_id=None, resolve=None)
            self.mentions[mid] = m
        return m

    def resolve_mention(self, mid: str, entity_id: str, confidence: float, method: str, now: str) -> None:
        m = self.mentions[mid]
        if self._ix is not None:
            if m["entity_id"] is None:
                self._ix["doc"].setdefault(m["doc_id"], set()).add(entity_id)
                self._ix["men"].setdefault(entity_id, []).append(mid)
            elif m["entity_id"] != entity_id:
                self._ix = None                       # re-link of an already linked mention: rebuild lazily
        m["entity_id"] = entity_id
        m["resolve"] = dict(confidence=round(confidence, 3), method=method, ts=now)
        e = self.entities[entity_id]
        e["pending_changes"] = e.get("pending_changes", 0) + 1

    # ------------------------------------------------------------ entities / aliases
    def create_entity(self, etype: str, name: str, now: str, **attrs) -> dict:
        e = dict(id=new_id("ent"), type=etype, name=name, given=None, family=None, title=None, role=None, org=None,
                 emails=[], status="active", summary="", summary_version=0, summary_updated_at=None, pending_changes=1,
                 embedding=None, isolated_ok=False, last_checked_at=None, created_at=now, merged_into=None)
        e.update({k: v for k, v in attrs.items() if v is not None})
        self.entities[e["id"]] = e
        if self._fz is not None:
            self._fz_add(e)
        return e

    # --- fuzzy-name pool: entities bucketed by (type, length of canonical name). SequenceMatcher.ratio() >= 0.85 needs
    #     2*min(a,b)/(a+b) >= 0.85, i.e. a length within [0.739, 1.353] x the query length, so other buckets cannot match.
    def _fz_add(self, e: dict) -> None:
        from .util import canon
        self._fz["seq"][e["id"]] = len(self._fz["seq"])
        self._fz["b"].setdefault((e["type"], len(canon(e["name"]))), []).append(e["id"])

    def rename(self, e: dict, name: str) -> None:
        if name == e["name"]:
            return
        from .util import canon
        if self._fz is not None:
            old = self._fz["b"].get((e["type"], len(canon(e["name"]))), [])
            if e["id"] in old:
                old.remove(e["id"])
            self._fz["b"].setdefault((e["type"], len(canon(name))), []).append(e["id"])     # order restored by seq at query time
        e["name"] = name

    def fuzzy_pool(self, etype: str, norm: str) -> list[dict]:
        """Active entities of `etype` whose name length makes a >=0.85 ratio possible, in creation order."""
        if self._fz is None:
            self._fz = dict(seq={}, b={})
            for e in self.entities.values():
                self._fz_add(e)
        n = len(norm)
        lo, hi = int(n * 0.739), int(n * 1.353) + 1
        ids = []
        for L in range(lo, hi + 1):
            ids += self._fz["b"].get((etype, L), [])
        ids.sort(key=self._fz["seq"].__getitem__)
        return [self.entities[i] for i in ids]

    def add_alias(self, norm: str, entity_id: str, kind: str = "full") -> None:
        if not norm:
            return
        lst = self.aliases.setdefault(norm, [])
        for a in lst:
            if a["entity_id"] == entity_id:
                # a stronger kind wins (full > family > given)
                if kind == "full":
                    a["kind"] = "full"
                return
        lst.append(dict(entity_id=entity_id, kind=kind))

    def alias_lookup(self, norm: str, etype: str | None = None) -> list[dict]:
        out = []
        for a in self.aliases.get(norm, []):
            e = self.entities[a["entity_id"]]
            if e["status"] == "merged" or (etype and e["type"] != etype):
                continue
            out.append(e)
        return out

    def aliases_of(self, entity_id: str) -> list[str]:
        return [n for n, lst in self.aliases.items() if any(a["entity_id"] == entity_id for a in lst)]

    def live_entities(self):
        return [e for e in self.entities.values() if e["status"] not in ("merged",)]

    def resolve_merged(self, entity_id: str) -> str:
        seen = set()
        while self.entities[entity_id].get("merged_into") and entity_id not in seen:
            seen.add(entity_id)
            entity_id = self.entities[entity_id]["merged_into"]
        return entity_id

    # ------------------------------------------------------------ edges
    def add_rel(self, head: str, tail: str, **props) -> dict:
        self._rel_seq += 1
        r = dict(id=self._rel_seq, head=head, tail=tail, **props)
        self.rels[r["id"]] = r
        if self._ix is not None:
            self._ix["rel"].setdefault(head, []).append(r["id"])
            if tail != head:
                self._ix["rel"].setdefault(tail, []).append(r["id"])
        return r

    def rels_of(self, entity_id: str, active_only: bool = True, direction: str = "both") -> list[dict]:
        out = []
        if self.use_index:
            for rid in self._index()["rel"].get(entity_id, ()):
                r = self.rels.get(rid)
                if r is None or (active_only and not is_active(r)):
                    continue
                if (direction in ("both", "out") and r["head"] == entity_id) or (direction in ("both", "in") and r["tail"] == entity_id):
                    out.append(r)
            return out
        for r in self.rels.values():
            if active_only and not is_active(r):
                continue
            if (direction in ("both", "out") and r["head"] == entity_id) or (direction in ("both", "in") and r["tail"] == entity_id):
                out.append(r)
        return out

    def neighbours(self, entity_id: str, current_only: bool = False) -> set[str]:
        out = set()
        for r in self.rels_of(entity_id):
            if current_only and not is_current(r):
                continue
            out.add(r["tail"] if r["head"] == entity_id else r["head"])
        return out

    def doc_entities(self, doc_id: str) -> set[str]:
        if self.use_index:
            return set(self._index()["doc"].get(doc_id, ()))
        return {m["entity_id"] for m in self.mentions.values() if m["doc_id"] == doc_id and m["entity_id"]}

    def mentions_of(self, entity_id: str) -> list[dict]:
        if self.use_index:
            return [self.mentions[i] for i in self._index()["men"].get(entity_id, ()) if i in self.mentions]
        return [m for m in self.mentions.values() if m["entity_id"] == entity_id]

    def orphans(self, include_isolated_ok: bool = False) -> list[dict]:
        out = []
        for e in self.live_entities():
            if e["status"] != "active" or (e.get("isolated_ok") and not include_isolated_ok):
                continue
            if not any(True for r in self.rels_of(e["id"])):
                out.append(e)
        return out

    # ------------------------------------------------------------ export
    def to_json(self) -> dict:
        ents = [{k: v for k, v in e.items() if k != "embedding"} for e in self.entities.values()]
        return dict(documents=list(self.documents.values()), mentions=list(self.mentions.values()), entities=ents,
                    aliases=[dict(norm=n, **a) for n, lst in self.aliases.items() for a in lst],
                    rels=list(self.rels.values()), possible_same_as=self.possible, changesets=self.changesets)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1, default=str), encoding="utf-8")

    def export_cypher(self, dim: int = 384) -> str:
        """Memgraph Cypher: schema (13.4/15.7) followed by idempotent MERGE statements (13.9). Untested live."""
        q = lambda v: json.dumps(v, ensure_ascii=False, default=str)
        out = [MEMGRAPH_SCHEMA % dim]
        for d in self.documents.values():
            out.append(f"MERGE (d:Document {{id:{q(d['id'])}}}) SET d.source={q(d['source'])}, d.sender={q(d['sender'])}, d.ts={q(d['ts'])};")
        for e in self.entities.values():
            props = {k: v for k, v in e.items() if k != "embedding" and v is not None}
            emap = "{" + ", ".join(f"{k}: {q(v)}" for k, v in props.items()) + "}"
            out.append(f"MERGE (e:Entity {{id:{q(e['id'])}}}) SET e += {emap};")
        for m in self.mentions.values():
            out.append(f"MERGE (m:Mention {{id:{q(m['id'])}}}) SET m.text={q(m['text'])}, m.chunk_id={q(m['chunk_id'])}, m.ts={q(m['ts'])}, m.score={m['score']:.4f};")
            out.append(f"MATCH (d:Document {{id:{q(m['doc_id'])}}}), (m:Mention {{id:{q(m['id'])}}}) MERGE (d)-[:HAS_MENTION]->(m);")
            if m["entity_id"]:
                rs = m["resolve"] or {}
                out.append(f"MATCH (m:Mention {{id:{q(m['id'])}}}), (e:Entity {{id:{q(m['entity_id'])}}}) "
                           f"MERGE (m)-[r:RESOLVES_TO]->(e) SET r.confidence={rs.get('confidence', 0)}, r.method={q(rs.get('method'))};")
        for norm, lst in self.aliases.items():
            for a in lst:
                out.append(f"MERGE (a:Alias {{norm:{q(norm)}}}) WITH a MATCH (e:Entity {{id:{q(a['entity_id'])}}}) "
                           f"MERGE (a)-[x:ALIAS_OF]->(e) SET x.kind={q(a['kind'])};")
        for r in self.rels.values():
            props = {k: v for k, v in r.items() if k not in ("head", "tail", "id") and v is not None}
            cmap = "{" + ", ".join(f"{k}: {q(v)}" for k, v in props.items()) + "}"   # Cypher maps use bare keys
            out.append(f"MATCH (h:Entity {{id:{q(r['head'])}}}), (t:Entity {{id:{q(r['tail'])}}}) CREATE (h)-[:REL {cmap}]->(t);")
        for p in self.possible:
            out.append(f"MATCH (a:Entity {{id:{q(p['a'])}}}), (b:Entity {{id:{q(p['b'])}}}) "
                       f"MERGE (a)-[p:POSSIBLE_SAME_AS]->(b) SET p.score={p['score']}, p.status={q(p['status'])};")
        return "\n".join(out) + "\n"

    def export_turtle_star(self) -> str:
        """RDF-star export (section 7) - only needed for sharing / ontologies."""
        slug = lambda e: "ex:" + "".join(c if c.isalnum() else "_" for c in self.entities[e]["name"]).strip("_")
        out = ["@prefix ex: <http://example.org/> .", ""]
        for r in self.rels.values():
            if not is_active(r):
                continue
            pred = "ex:" + "".join(w.capitalize() if i else w for i, w in enumerate(r["type"].split()))
            triple = f"{slug(r['head'])} {pred} {slug(r['tail'])}"
            out.append(f"{triple} .")
            out.append(f"<< {triple} >> ex:confidence {r.get('confidence', 0):.3f} ; ex:validFrom \"{r.get('valid_from')}\" ; "
                       f"ex:source ex:{r['sources'][0] if r.get('sources') else 'unknown'} .")
        return "\n".join(out) + "\n"
