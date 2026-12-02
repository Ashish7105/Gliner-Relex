"""Self-healing knowledge graph (guide section 15).

Detectors (symbolic, free) -> Issue queue (dedupe by key, priority, attempts, backoff) -> Explorer -> Reasoner
(rules first, LLM only when needed) -> Verifier (evidence, schema, time rules) -> Executor (reversible ChangeSet)
-> Learner (review outcomes tune auto-apply).  Never hard-deletes: valid_till / retracted / quarantined / merged.
Rollout modes (15.13): detect_only | propose_only | auto_low | auto_medium.
"""
from __future__ import annotations

import copy
from collections import Counter
from difflib import SequenceMatcher

from .graph import Graph, is_active, is_current
from .llm import supported_by
from .profiles import render_summary
from .resolver import Context, name_compat, parse_name
from .temporal import log_change
from .util import canon, now_iso, sha

RISK = {
    "refresh_summary": "low", "add_alias": "low", "clear_date": "low", "add_evidence": "low",
    "no_change": "low", "need_more_evidence": "low",
    "link_mention": "medium", "close_fact": "medium", "retract_fact": "medium", "add_fact": "medium",
    "mark_isolated_ok": "medium",
    "merge_entities": "high", "split_entity": "high", "quarantine": "high", "merge_labels": "high", "retype_entity": "high",
}
PRIORITY = {"contradiction": 90, "functional_conflict": 80, "duplicate": 70, "schema_violation": 60, "impossible_dates": 85,
            "weak_fact": 50, "orphan": 40, "unresolved_mention": 65, "label_drift": 30, "stale_summary": 10}


class Healer:
    def __init__(self, pipe, mode: str | None = None):
        self.pipe, self.g, self.labels, self.cfg = pipe, pipe.g, pipe.labels, pipe.cfg
        self.mode = mode or self.cfg.heal_mode
        self.tick = 0
        self.snaps: dict[str, dict] = {}
        self.learner: dict[str, Counter] = {}
        self.applied = Counter()
        self.undone = 0
        self.high_risk_today = 0
        self.paused = False
        self.invariant_failures = 0
        self.report = Counter()
        self.locks: set[str] = set()

    def now(self) -> str:
        return self.pipe._now()

    # ================================================================ detectors (15.8)
    def detect(self) -> list[dict]:
        g, found = self.g, []
        add = lambda kind, key, targets, **x: found.append(dict(kind=kind, key=key, targets=targets, **x))
        for e in g.orphans():
            add("orphan", f"orphan:{e['id']}", [e["id"]])
        for m in g.mentions.values():
            if m["entity_id"] is None and m["doc_id"] in g.documents:
                add("unresolved_mention", f"unresolved:{m['id']}", [m["id"]])
        seen = set()
        for norm, lst in g.aliases.items():
            full = [a for a in lst if a["kind"] == "full" and g.entities[a["entity_id"]]["status"] == "active"]
            for i in range(len(full)):
                for j in range(i + 1, len(full)):
                    a, b = g.entities[full[i]["entity_id"]], g.entities[full[j]["entity_id"]]
                    if a["type"] == b["type"] and (a["id"], b["id"]) not in seen:
                        seen.add((a["id"], b["id"]))
                        add("duplicate", f"dup:{min(a['id'], b['id'])}:{max(a['id'], b['id'])}", [a["id"], b["id"]], via=norm)
        for p in g.possible:
            if p["status"] == "pending":
                a, b = p["a"], p["b"]
                if g.entities[a]["status"] == "active" and g.entities[b]["status"] == "active" and (a, b) not in seen and (b, a) not in seen:
                    seen.add((a, b))
                    add("duplicate", f"dup:{min(a, b)}:{max(a, b)}", [a, b], via="possible_same_as", score=p["score"])
        # functional conflicts
        by = {}
        for r in g.rels.values():
            lab = self.labels.by_name(r["type"], "relation_type")
            if lab and lab.functional and is_current(r):
                by.setdefault((r["head"], r["type"]), []).append(r)
        for (h, t), rs in by.items():
            for i in range(len(rs)):
                for j in range(i + 1, len(rs)):
                    if rs[i]["tail"] != rs[j]["tail"]:
                        add("functional_conflict", f"func:{rs[i]['id']}:{rs[j]['id']}", [rs[i]["id"], rs[j]["id"]])
        for r in g.rels.values():
            if is_active(r):
                if r.get("valid_from") and r.get("valid_till") and r["valid_till"] < r["valid_from"]:
                    add("impossible_dates", f"dates:{r['id']}", [r["id"]])
                if r.get("evidence_count", 1) <= 1 and r["confidence"] < self.cfg.heal_weak_fact_floor and r.get("extractor") != "header":
                    add("weak_fact", f"weak:{r['id']}", [r["id"]])
            lab = self.labels.by_name(r["type"], "relation_type")
            if lab and is_active(r):
                h, t = g.entities[r["head"]], g.entities[r["tail"]]
                if (lab.head_types and h["type"] not in lab.head_types and h["type"] != "other") or \
                   (lab.tail_types and t["type"] not in lab.tail_types and t["type"] != "other"):
                    add("schema_violation", f"schema:{r['id']}", [r["id"]])
        # contradictions on the same pair (still active) and quarantined facts waiting for a human
        for r in g.rels.values():
            lab = self.labels.by_name(r["type"], "relation_type")
            if not lab or not is_active(r) or not is_current(r):
                continue
            for o in g.rels.values():
                if o["id"] > r["id"] and o["head"] == r["head"] and o["tail"] == r["tail"] and is_active(o) and is_current(o) \
                        and o["type"].lower() in {x.lower() for x in lab.incompatible_with}:
                    add("contradiction", f"contra:{r['id']}:{o['id']}", [r["id"], o["id"]])
        for r in g.rels.values():
            if r.get("status") == "quarantined":
                add("contradiction", f"quarantined:{r['id']}", [r["id"]], quarantined=True)
        for a, b, s in self.labels.near_duplicates(0.93):
            add("label_drift", f"label:{a}:{b}", [a, b], sim=s)
        for e in g.live_entities():
            if e["status"] == "active" and e.get("pending_changes", 0) >= self.cfg.summary_refresh_after:
                add("stale_summary", f"summary:{e['id']}", [e["id"]])
        # stale open-ended facts are only flagged (15.5)
        cutoff = f"{int(self.now()[:4]) - max(1, self.cfg.heal_stale_days // 365)}{self.now()[4:10]}"
        self.report["stale_flagged"] = sum(1 for r in g.rels.values() if is_current(r) and r["updated_at"][:10] < cutoff)
        for d in found:
            self._upsert_issue(d)
        return found

    def _upsert_issue(self, d: dict) -> dict:
        i = self.g.issues.get(d["key"])
        now = self.now()
        if i is None:
            i = dict(key=d["key"], kind=d["kind"], targets=d["targets"], priority=PRIORITY.get(d["kind"], 20), status="open",
                     attempts=0, created_at=now, updated_at=now, next_try_tick=0, extra={k: v for k, v in d.items() if k not in ("kind", "key", "targets")})
            self.g.issues[d["key"]] = i
        else:
            i["updated_at"] = now
        return i

    # ================================================================ main loop (15.10)
    def run(self, rounds: int = 3, max_steps: int = 500) -> dict:
        self.report = Counter()
        for _ in range(rounds):
            self.tick += 10
            self.detect()
            steps = 0
            while steps < max_steps:
                issue = self.next_issue()
                if issue is None:
                    break
                steps += 1
                self.process(issue)
        return self.summary()

    def next_issue(self):
        due = [i for i in self.g.issues.values() if i["status"] == "open" and i["next_try_tick"] <= self.tick]
        due = [i for i in due if not (set(i["targets"]) & self.locks)]
        return max(due, key=lambda i: i["priority"], default=None)

    def process(self, issue: dict):
        self.report["issues_processed"] += 1
        if self.mode == "detect_only":
            issue["status"] = "detected"
            return
        self.locks |= set(issue["targets"])
        try:
            if not self._targets_alive(issue):
                issue["status"] = "resolved"; return
            ctx = self.explore(issue)
            if ctx.get("hash") == issue.get("ctx_hash") and issue["attempts"] > 0:
                self.report["snoozed_unchanged"] += 1
                issue["next_try_tick"] = self.tick + 2 ** issue["attempts"]; return
            issue["ctx_hash"] = ctx.get("hash")
            prop = self.rules(issue, ctx) or self.reason(issue, ctx)
            ok, why = self.verify(prop, issue, ctx)
            issue["attempts"] += 1
            if not ok:
                self.report["verifier_rejected"] += 1
                self._backoff(issue, why); return
            if prop["action"] in ("need_more_evidence", "no_change"):
                if prop["action"] == "no_change":
                    issue["status"] = "resolved"
                else:
                    self._backoff(issue, prop["reason"])
                return
            if self.auto_allowed(prop):
                cs = self.apply(prop, actor="healer")
                issue["status"] = "resolved"; issue["changeset"] = cs["id"] if cs else None
                self._enqueue_neighbours(prop)
            else:
                self.g.review.append(dict(kind="proposal", issue=issue["key"], proposal=prop, status="open"))
                issue["status"] = "in_review"
                self.report["sent_to_review"] += 1
        finally:
            self.locks -= set(issue["targets"])

    def _backoff(self, issue, why):
        if issue["attempts"] >= self.cfg.heal_max_attempts:
            issue["status"] = "stuck"; issue["reason"] = why
            self.report["stuck"] += 1
        else:
            issue["next_try_tick"] = self.tick + 2 ** issue["attempts"]; issue["reason"] = why

    def _enqueue_neighbours(self, prop):
        if prop["action"] == "merge_entities":
            self._upsert_issue(dict(kind="stale_summary", key=f"summary:{prop['args']['to']}", targets=[prop["args"]["to"]]))

    def _targets_alive(self, issue) -> bool:
        g, k = self.g, issue["kind"]
        t = issue["targets"]
        if k == "orphan":
            e = g.entities.get(t[0]); return bool(e and e["status"] == "active" and not e["isolated_ok"] and not g.rels_of(e["id"]))
        if k == "unresolved_mention":
            return g.mentions[t[0]]["entity_id"] is None
        if k == "duplicate":
            return all(g.entities[x]["status"] == "active" for x in t)
        if k in ("functional_conflict", "impossible_dates", "weak_fact", "schema_violation"):
            return all(x in g.rels and is_active(g.rels[x]) for x in t) and (k != "functional_conflict" or all(is_current(g.rels[x]) for x in t))
        if k == "contradiction":
            return all(x in g.rels and g.rels[x].get("status") in ("active", "quarantined") for x in t)
        if k == "stale_summary":
            return g.entities[t[0]].get("pending_changes", 0) >= self.cfg.summary_refresh_after
        return True

    # ================================================================ explorer
    def explore(self, issue: dict) -> dict:
        g = self.g
        ctx = dict(issue=issue)
        k = issue["kind"]
        if k in ("orphan", "duplicate", "stale_summary"):
            ctx["entities"] = [g.entities[x] for x in issue["targets"] if x in g.entities]
            ctx["mentions"] = {e["id"]: g.mentions_of(e["id"]) for e in ctx["entities"]}
            ctx["facts"] = {e["id"]: g.rels_of(e["id"]) for e in ctx["entities"]}
            sig = [(e["id"], e.get("pending_changes"), len(ctx["facts"][e["id"]]), len(ctx["mentions"][e["id"]])) for e in ctx["entities"]]
        elif k == "unresolved_mention":
            ctx["mention"] = g.mentions[issue["targets"][0]]
            sig = [len(g.entities)]
        elif k == "label_drift":
            sig = [len(self.labels.records)]
        else:
            ctx["edges"] = [g.rels[x] for x in issue["targets"] if x in g.rels]
            sig = [(r["id"], r["updated_at"], r.get("status"), r.get("valid_till")) for r in ctx["edges"]]
        ctx["hash"] = sha(repr(sig))
        return ctx

    # ================================================================ reasoner: symbolic rules first
    def rules(self, issue: dict, ctx: dict) -> dict | None:
        g, k = self.g, issue["kind"]
        if k == "stale_summary":
            return self._p("refresh_summary", dict(entity_id=issue["targets"][0]), 0.99, "pending changes over threshold")
        if k == "label_drift":
            a, b = issue["targets"]
            return self._p("merge_labels", dict(keep=a, drop=b, kind="relation_type"), 0.8, f"near-duplicate labels (sim {issue['extra'].get('sim', 0):.2f})")
        if k == "impossible_dates":
            r = ctx["edges"][0]
            return self._p("clear_date", dict(edge_id=r["id"], field="valid_till"), 0.9, "valid_till earlier than valid_from", r["sources"])
        if k == "weak_fact":
            r = ctx["edges"][0]
            sup = r.get("support", "")
            h, t = g.entities[r["head"]]["name"], g.entities[r["tail"]]["name"]
            if sup and supported_by(sup, h.split()[-1], t.split()[-1]):
                r["last_verified_at"] = self.now()
                return self._p("no_change", {}, 0.9, "weak fact re-verified against its supporting sentence")
            return self._p("retract_fact", dict(edge_id=r["id"], reason="ungrounded weak fact"), 0.85, "single low-confidence source, no supporting span", r["sources"])
        if k == "functional_conflict":
            a, b = ctx["edges"]
            solid = lambda r: r.get("valid_from") and r.get("valid_from_basis") in ("stated", "resolved")
            if solid(a) and solid(b) and a["valid_from"] != b["valid_from"]:
                old, new = (a, b) if a["valid_from"] < b["valid_from"] else (b, a)
                return self._p("close_fact", dict(edge_id=old["id"], valid_till=new["valid_from"]), 0.9,
                               "both dated: close the older single-valued fact", old["sources"] + new["sources"])
            weak = a if a["confidence"] < b["confidence"] else b
            return self._p("quarantine", dict(edge_ids=[weak["id"]]), 0.6, "two current values, same date: quarantine the weaker until evidence arrives", weak["sources"])
        if k == "schema_violation":
            r = ctx["edges"][0]
            return self._p("retract_fact", dict(edge_id=r["id"], reason="head/tail type violates label store constraints"), 0.7,
                           f"{g.entities[r['head']]['type']} -[{r['type']}]-> {g.entities[r['tail']]['type']} not allowed", r["sources"])
        if k == "contradiction":
            if issue["extra"].get("quarantined"):
                return self._p("need_more_evidence", {}, 0.5, "quarantined fact awaits a human or new evidence")
            return self._p("quarantine", dict(edge_ids=issue["targets"]), 0.9, "incompatible relations on one pair; never guess")
        if k == "duplicate":
            a, b = ctx["entities"]
            return self._dup(a, b, issue)
        if k == "unresolved_mention":
            m = ctx["mention"]
            c = Context(m["doc_id"], m["context"], None, m["ts"], participants=set(getattr(self.pipe, "_participants", {}).get(m["doc_id"], set())))
            res, _ = self.pipe.resolver.decide(m["text"], m["etype"], c)
            if res.action == "link":
                return self._p("link_mention", dict(mention_id=m["id"], entity_id=res.entity_id, confidence=res.score), res.score, res.method, [m["id"]])
            return self._p("link_mention", dict(mention_id=m["id"], entity_id=None), 0.85, "no compatible entity: create new", [m["id"]])
        if k == "orphan":
            return None
        return None

    def _dup(self, a: dict, b: dict, issue) -> dict:
        parsed = parse_name(a["name"], a["type"])
        nc = name_compat(parsed, b, a["type"])
        if nc is None:
            return self._p("no_change", {}, 0.9, "names conflict: not duplicates")
        ea, eb = set(a.get("emails", [])), set(b.get("emails", []))
        if ea and eb and not (ea & eb) and a["type"] == "person" and issue["extra"].get("via") not in (None,) and \
                canon(a["name"]) != canon(b["name"]):
            return self._p("no_change", {}, 0.9, "conflicting strong identifiers")
        score = 0.55 * nc + (0.3 if (ea & eb) else 0) + (0.1 if issue["extra"].get("via") not in (None, "possible_same_as") else 0) \
            + (0.1 if a.get("org") == b.get("org") else 0)
        keep, drop = (a, b) if len(a["name"]) >= len(b["name"]) else (b, a)
        ev = [m["id"] for m in self.g.mentions_of(drop["id"])[:3]]
        return self._p("merge_entities", dict(**{"from": drop["id"], "to": keep["id"]}), min(0.95, score + 0.2), "shared alias / compatible names", ev)

    def reason(self, issue: dict, ctx: dict) -> dict:
        """Model-second step. Orphans: text-bridged repair (Agent-GRAFT idea) then LLM, then give up."""
        if issue["kind"] != "orphan":
            return self._p("need_more_evidence", {}, 0.3, "no rule matched")
        e = ctx["entities"][0]
        found = self._text_bridge(e, self.cfg.repair_relation_threshold)
        if found:
            return found
        if issue["attempts"] >= self.cfg.heal_max_attempts - 1:
            ev = [m["id"] for m in ctx["mentions"][e["id"]][:2]]
            return self._p("mark_isolated_ok", dict(entity_id=e["id"]), 0.6, "no relation recoverable from its source windows", ev)
        return self._p("need_more_evidence", {}, 0.3, "no relation recoverable yet")

    def _text_bridge(self, e: dict, thr: float) -> dict | None:
        """Re-run extraction on windows around the orphan's mentions, lower threshold, only pairs that involve it."""
        pipe, g = self.pipe, self.g
        recs = [r for r in self.labels.records.values() if r.kind == "relation_type" and r.status != "deprecated"]
        rel_names = self.labels.names(recs)
        ent_names = self.labels.names([r for r in self.labels.records.values() if r.kind == "entity_type" and r.status != "deprecated"]) + ["other"]
        best = None
        for m in g.mentions_of(e["id"]):
            text = pipe.doc_texts.get(m["doc_id"])
            if not text or m["span"][0] < 0:
                continue
            a0, b0 = max(0, m["span"][0] - 350), min(len(text), m["span"][1] + 350)
            win = text[a0:b0]
            ents, trs = pipe.extractor.run(win, ent_names, rel_names, self.cfg.entity_threshold, thr)
            for t in trs:
                for side, other in (("head", t.tail), ("tail", t.head)):
                    me = ents[t.head if side == "head" else t.tail]
                    ot = ents[other]
                    if canon(m["text"]) not in canon(me.text) and canon(me.text) not in canon(m["text"]):
                        continue
                    if ot.label == "date" or canon(ot.text) == canon(m["text"]):
                        continue
                    ok, _ = pipe._type_ok(ents[t.head], ents[t.tail], t.relation)
                    if ok and (best is None or t.score > best["score"]):
                        best = dict(score=t.score, relation=t.relation, other_text=ot.text, other_type=ot.label,
                                    other_span=(a0 + ot.start, a0 + ot.end), orphan_is_head=side == "head", doc_id=m["doc_id"],
                                    mention_id=m["id"], support=win[max(0, min(me.start, ot.start) - 20):max(me.end, ot.end) + 20])
        if not best:
            return None
        return self._p("add_fact", dict(orphan_id=e["id"], **best), best["score"], f"recovered '{best['relation']}' from source window at threshold {thr}", [best["mention_id"]])

    def _p(self, action, args, conf, reason, evidence=()):
        return dict(action=action, args=args, confidence=round(float(conf), 3), reason=reason, evidence=list(evidence), risk=RISK[action])

    # ================================================================ verifier (15.9)
    def verify(self, p: dict, issue: dict, ctx: dict) -> tuple[bool, str]:
        g, a = self.g, p["args"]
        for ev in p["evidence"]:
            if ev not in g.mentions:
                return False, f"evidence {ev} does not exist"
        act = p["action"]
        if act in ("close_fact", "clear_date"):
            r = g.rels.get(a["edge_id"])
            if not r:
                return False, "edge missing"
            if act == "close_fact" and r.get("valid_from") and a["valid_till"] and a["valid_till"] < r["valid_from"]:
                return False, "valid_till before valid_from (older source cannot close a newer fact)"
        if act == "merge_entities":
            f, t = g.entities.get(a["from"]), g.entities.get(a["to"])
            if not f or not t or f["id"] == t["id"] or f["type"] != t["type"]:
                return False, "invalid merge pair"
            if f["status"] != "active" or t["status"] != "active":
                return False, "entity not active"
            ef, et = set(f["emails"]), set(t["emails"])
            if ef and et and not (ef & et) and canon(f["name"]) != canon(t["name"]):
                return False, "conflicting strong identifiers"
        if act == "add_fact":
            rec = self.labels.by_name(a["relation"], "relation_type")
            if not rec:
                return False, "unknown relation"
            if rec.tail_types and a["other_type"] not in rec.tail_types + rec.head_types + ["other"]:
                return False, "type constraint"
        if act == "link_mention" and a.get("entity_id") and g.entities[a["entity_id"]]["status"] != "active":
            return False, "target entity merged"
        return True, ""

    # ================================================================ autonomy policy + learner
    def auto_allowed(self, p: dict) -> bool:
        if self.paused or self.mode in ("detect_only", "propose_only"):
            return False
        risk = p["risk"]
        st = self.learner.get(p["action"], Counter())
        n = st["accepted"] + st["rejected"]
        rate = st["accepted"] / n if n else None
        need = self.cfg.heal_auto_conf_medium
        if rate is not None and n >= 5:
            need += 0.1 if rate < 0.5 else (-0.1 if rate >= 0.9 else 0)
        if risk == "low":
            return True
        if risk == "medium":
            return self.mode == "auto_medium" and p["confidence"] >= need
        # high risk: only after the human has accepted this action type repeatedly (merges stay reviewed longest)
        if rate is not None and n >= 10 and rate >= 0.95 and p["confidence"] >= 0.95 and self.high_risk_today < self.cfg.heal_daily_high_risk_cap:
            return self.mode == "auto_medium"
        return False

    def review_decision(self, idx: int, accept: bool) -> bool:
        item = self.g.review[idx]
        if item["kind"] != "proposal" or item["status"] != "open":
            return False
        act = item["proposal"]["action"]
        c = self.learner.setdefault(act, Counter())
        if accept:
            ok, _ = self.verify(item["proposal"], self.g.issues[item["issue"]], {})
            if not ok:
                return False
            self.apply(item["proposal"], actor="human", force=True)
            c["accepted"] += 1
            item["status"] = "accepted"
            self.g.issues[item["issue"]]["status"] = "resolved"
        else:
            c["rejected"] += 1
            item["status"] = "rejected"
            self.g.issues[item["issue"]]["status"] = "rejected"
        return True

    def approve_all(self, actions: set | None = None) -> int:
        n = 0
        for i, it in enumerate(self.g.review):
            if it["kind"] == "proposal" and it["status"] == "open" and (actions is None or it["proposal"]["action"] in actions):
                n += self.review_decision(i, True)
        return n

    # ================================================================ executor with reversible ChangeSets (15.3 #7)
    def _snapshot(self, entity_ids=(), rel_ids=(), mention_ids=(), alias_norms=()):
        g = self.g
        return dict(
            entities={i: copy.deepcopy({k: v for k, v in g.entities[i].items()}) for i in entity_ids if i in g.entities},
            rels={i: copy.deepcopy(g.rels[i]) for i in rel_ids if i in g.rels},
            mentions={i: copy.deepcopy(g.mentions[i]) for i in mention_ids if i in g.mentions},
            aliases={n: copy.deepcopy(g.aliases.get(n)) for n in alias_norms},
            labels=None, new_entities=[], new_rels=[], new_mentions=[], possible=copy.deepcopy(g.possible))

    def _restore(self, s: dict):
        g = self.g
        for i, v in s["entities"].items():
            g.entities[i].clear(); g.entities[i].update(v)
        for i, v in s["rels"].items():
            g.rels[i] = v
        for i, v in s["mentions"].items():
            g.mentions[i] = v
        for n, v in s["aliases"].items():
            if v is None:
                g.aliases.pop(n, None)
            else:
                g.aliases[n] = v
        for i in s["new_entities"]:
            g.entities.pop(i, None)
        for i in s["new_rels"]:
            g.rels.pop(i, None)
        for i in s["new_mentions"]:
            g.mentions.pop(i, None)
        g.possible[:] = s["possible"]
        g.invalidate()

    def apply(self, p: dict, actor: str = "healer", force: bool = False) -> dict | None:
        g, a, act, now = self.g, p["args"], p["action"], self.now()
        if p["risk"] == "high":
            self.high_risk_today += 1
        snap, after = None, {}
        if act == "refresh_summary":
            e = g.entities[a["entity_id"]]
            snap = self._snapshot([e["id"]])
            self._refresh_one(e, now)
        elif act == "add_alias":
            snap = self._snapshot([a["entity_id"]], alias_norms=[a["norm"]])
            g.add_alias(a["norm"], a["entity_id"], a.get("kind", "family"))
        elif act == "add_evidence":
            snap = self._snapshot(rel_ids=[a["edge_id"]]); r = g.rels[a["edge_id"]]
            r["sources"].append(a["mention_id"]); r["evidence_count"] += 1; r["updated_at"] = now
        elif act == "clear_date":
            snap = self._snapshot(rel_ids=[a["edge_id"]]); r = g.rels[a["edge_id"]]
            r[a["field"]] = None; r["updated_at"] = now
        elif act == "close_fact":
            snap = self._snapshot(rel_ids=[a["edge_id"]]); r = g.rels[a["edge_id"]]
            r["valid_till"] = a["valid_till"]; r["updated_at"] = now
        elif act == "retract_fact":
            snap = self._snapshot(rel_ids=[a["edge_id"]]); r = g.rels[a["edge_id"]]
            r["status"] = "retracted"; r["retracted_reason"] = a["reason"]; r["updated_at"] = now
        elif act == "quarantine":
            snap = self._snapshot(rel_ids=a["edge_ids"])
            for i in a["edge_ids"]:
                g.rels[i]["status"] = "quarantined"; g.rels[i]["updated_at"] = now
        elif act == "mark_isolated_ok":
            snap = self._snapshot([a["entity_id"]]); g.entities[a["entity_id"]]["isolated_ok"] = True
        elif act == "retype_entity":
            snap = self._snapshot([a["entity_id"]]); g.entities[a["entity_id"]]["type"] = a["type"]; g.invalidate()
        elif act == "merge_entities":
            snap = self._merge(a["from"], a["to"], now)
        elif act == "split_entity":
            snap = self._split(a["entity_id"], a["mention_ids"], now)
        elif act == "merge_labels":
            self.labels.merge_labels(a["keep"], a["drop"], a.get("kind", "relation_type"))
            snap = self._snapshot()
            for r in g.rels.values():
                if canon(r["type"]) == canon(a["drop"]):
                    snap["rels"][r["id"]] = copy.deepcopy(r)
                    r["type"] = a["keep"]
        elif act == "link_mention":
            snap = self._snapshot(mention_ids=[a["mention_id"]])
            m = g.mentions[a["mention_id"]]
            if a.get("entity_id"):
                g.resolve_mention(m["id"], a["entity_id"], a.get("confidence", p["confidence"]), "healer", now)
                snap["entities"][a["entity_id"]] = copy.deepcopy(g.entities[a["entity_id"]])
            else:
                before = set(g.entities)
                c = Context(m["doc_id"], m["context"], None, m["ts"])
                self.pipe.resolver.resolve(m["id"], m["text"], m["etype"], c, now)
                snap["new_entities"] = [i for i in g.entities if i not in before]
        elif act == "add_fact":
            snap = self._add_fact(a, now)
        else:
            return None
        cs = log_change(g, act, actor, p["reason"], dict(args=a), dict(risk=p["risk"], mode=self.mode), p["confidence"], p["evidence"])
        self.snaps[cs["id"]] = snap
        self.applied[act] += 1
        self.report[f"applied_{act}"] += 1
        self._check_invariants(cs)
        return cs

    def undo(self, cs_id: str) -> bool:
        cs = next((c for c in self.g.changesets if c["id"] == cs_id), None)
        if not cs or cs["status"] != "applied" or cs_id not in self.snaps:
            return False
        self._restore(self.snaps[cs_id]); cs["status"] = "undone"
        self.undone += 1
        self._kill_switch()
        return True

    def _refresh_one(self, e: dict, now: str):
        e["pending_changes"] = max(e.get("pending_changes", 0), 1)
        e["summary"] = render_summary(self.g, e)
        e["embedding"] = self.pipe.emb.one(e["summary"])
        e["summary_version"] = e.get("summary_version", 0) + 1
        e["summary_updated_at"] = now; e["pending_changes"] = 0

    # ---- merge / split (13.11)
    def _merge(self, frm: str, to: str, now: str) -> dict:
        g = self.g
        mids = [m["id"] for m in g.mentions_of(frm)]
        rids = [r["id"] for r in g.rels.values() if r["head"] == frm or r["tail"] == frm]
        norms = [n for n, lst in g.aliases.items() if any(x["entity_id"] == frm for x in lst)]
        snap = self._snapshot([frm, to], rids, mids, norms)
        for mid in mids:
            m = g.mentions[mid]
            m["entity_id"] = to
            m["resolve"] = dict(confidence=m["resolve"]["confidence"] if m["resolve"] else 0, method="merge", ts=now)
        g.invalidate()
        for rid in rids:
            r = g.rels[rid]
            if r["head"] == frm: r["head"] = to
            if r["tail"] == frm: r["tail"] = to
            r["updated_at"] = now
            if r["head"] == r["tail"]:
                r["status"] = "retracted"; r["retracted_reason"] = "self loop after merge"
        g.invalidate()
        for n in norms:
            for x in g.aliases[n]:
                if x["entity_id"] == frm:
                    x["entity_id"] = to
            seen, uniq = set(), []
            for x in g.aliases[n]:
                if x["entity_id"] not in seen:
                    seen.add(x["entity_id"]); uniq.append(x)
            g.aliases[n] = uniq
        f, t = g.entities[frm], g.entities[to]
        t["emails"] = sorted(set(t["emails"]) | set(f["emails"]))
        for k in ("given", "family", "title"):
            t[k] = t.get(k) or f.get(k)
        f["status"] = "merged"; f["merged_into"] = to       # never deleted: old references still resolve
        for p in g.possible:
            if {p["a"], p["b"]} == {frm, to} and p["status"] == "pending":
                p["status"] = "confirmed"
        # collapse duplicate current facts created by the merge (evidence, not duplicates)
        seen = {}
        for rid in rids:
            r = g.rels[rid]
            if not is_active(r):
                continue
            k = (r["head"], r["tail"], r["type"], r.get("valid_till"))
            if k in seen:
                keep = seen[k]
                keep["sources"] = sorted(set(keep["sources"]) | set(r["sources"])); keep["evidence_count"] = len(keep["sources"])
                r["status"] = "retracted"; r["retracted_reason"] = "duplicate after merge"
            else:
                seen[k] = r
        self._refresh_one(t, now)
        return snap

    def _split(self, eid: str, mention_ids: list, now: str) -> dict:
        g = self.g
        rids = [r["id"] for r in g.rels.values() if (r["head"] == eid or r["tail"] == eid) and set(r["sources"]) & set(mention_ids)]
        snap = self._snapshot([eid], rids, mention_ids)
        old = g.entities[eid]
        ne = g.create_entity(old["type"], old["name"], now)
        snap["new_entities"].append(ne["id"])
        for mid in mention_ids:
            g.mentions[mid]["entity_id"] = ne["id"]
        for rid in rids:
            r = g.rels[rid]
            if r["head"] == eid: r["head"] = ne["id"]
            if r["tail"] == eid: r["tail"] = ne["id"]
        g.invalidate()
        self._refresh_one(old, now); self._refresh_one(ne, now)
        return snap

    def _add_fact(self, a: dict, now: str) -> dict:
        from .temporal import write_fact
        g, pipe = self.g, self.pipe
        before_e, before_r, before_m = set(g.entities), set(g.rels), set(g.mentions)
        oid = a["orphan_id"]
        doc = g.documents[a["doc_id"]]
        text = pipe.doc_texts[a["doc_id"]]
        s0, s1 = a["other_span"]
        mid = f"{a['doc_id']}:{s0}-{s1}:{sha(canon(a['other_text']), 6)}"
        snap = self._snapshot([oid], mention_ids=[mid])
        g.add_mention(mid, a["doc_id"], a["other_text"], (s0, s1), f"{a['doc_id']}#repair", doc["ts"], 0.5, a["other_type"], text[max(0, s0 - 80):s1 + 80])
        if g.mentions[mid]["entity_id"] is None:
            ctx = Context(a["doc_id"], a["support"], pipe.emb.one(a["support"]), doc["ts"], participants=set(getattr(pipe, "_participants", {}).get(a["doc_id"], set())))
            pipe.resolver.resolve(mid, a["other_text"], a["other_type"], ctx, now)
        oth = g.mentions[mid]["entity_id"]
        h, t = (oid, oth) if a["orphan_is_head"] else (oth, oid)
        if h != t:
            write_fact(g, self.labels, h, t, a["relation"], a["score"], a["mention_id"], now, None, None, doc["ts"], "repair")
        snap["new_entities"] = [i for i in g.entities if i not in before_e]
        snap["new_rels"] = [i for i in g.rels if i not in before_r]
        snap["new_mentions"] = [i for i in g.mentions if i not in before_m]
        return snap

    # ================================================================ safety rails (15.11)
    def _check_invariants(self, cs: dict):
        g, bad = self.g, []
        for m in g.mentions.values():
            if m["doc_id"] not in g.documents:
                bad.append(f"mention {m['id']} has no document")
            if m["entity_id"] and m["entity_id"] not in g.entities:
                bad.append(f"mention {m['id']} -> missing entity")
        for r in g.rels.values():
            if r["head"] not in g.entities or r["tail"] not in g.entities:
                bad.append(f"rel {r['id']} dangling")
        if bad:
            self.invariant_failures += 1
            cs["invariant_failures"] = bad[:3]
            self.undo(cs["id"])
            self.report["invariant_rollbacks"] += 1
            self._kill_switch()

    def _kill_switch(self):
        n = sum(self.applied.values())
        if self.invariant_failures >= 2 or (n >= 5 and self.undone / max(n, 1) > self.cfg.heal_kill_switch_undo_rate):
            self.paused = True
            self.report["kill_switch"] = 1

    def summary(self) -> dict:
        issues = Counter((i["kind"], i["status"]) for i in self.g.issues.values())
        return dict(report=dict(self.report), issues={f"{k}:{s}": n for (k, s), n in sorted(issues.items())},
                    review_open=sum(1 for r in self.g.review if r["status"] == "open"), paused=self.paused)
