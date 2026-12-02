"""Error-injection test (guide 15.12): copy a clean graph, inject known defects, run the healer, then measure how many
defects were found / fixed correctly and whether any clean fact was broken.  Needs no GLiNER model (dummy extractor)."""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kg_poc.config import Config
from kg_poc.healer import Healer
from kg_poc.pipeline import Pipeline
from kg_poc.preprocess import Document
from kg_poc.resolver import Context
from kg_poc.temporal import write_fact

NOW = "2026-11-17T00:00:00Z"
DOC_TS = "2026-03-02T00:00:00Z"


class NoModel:                       # healer repair needs an extractor; here it finds nothing
    def run(self, *a, **k):
        return [], []


def build_clean() -> Pipeline:
    pipe = Pipeline(Config(), extractor=NoModel(), now=NOW)
    g, R = pipe.g, pipe.resolver
    doc = Document("d1", "email", "Priya joined Docfyn. Amit Rao works at Heritage Hospitals.", DOC_TS, sections=[(0, 60)])
    g.add_document(doc)
    pipe.doc_texts["d1"] = doc.text
    ent = {}
    people = [("Priya Sharma", "person"), ("Docfyn", "organization"), ("Acme Digital", "organization"),
              ("Amit Rao", "person"), ("Sunita Rao", "person"), ("Heritage Hospitals", "organization"),
              ("Google Ads budget", "budget")]
    for i, (name, t) in enumerate(people):
        mid = f"d1:{i}"
        g.add_mention(mid, "d1", name, (i, i + 1), "d1#0", DOC_TS, 0.9, t, name)
        R.resolve(mid, name, t, Context("d1", name, None, DOC_TS), NOW)
        ent[name] = g.mentions[mid]["entity_id"]
    stated = lambda d: dict(date=d, precision="day", basis="stated")
    L = pipe.labels
    write_fact(g, L, ent["Priya Sharma"], ent["Docfyn"], "works at", 0.95, "d1:0", NOW, stated("2026-03-01"), "start", DOC_TS)
    write_fact(g, L, ent["Amit Rao"], ent["Heritage Hospitals"], "works at", 0.9, "d1:3", NOW, stated("2026-01-01"), "start", DOC_TS)
    write_fact(g, L, ent["Sunita Rao"], ent["Heritage Hospitals"], "works at", 0.9, "d1:4", NOW, stated("2026-01-01"), "start", DOC_TS)
    write_fact(g, L, ent["Heritage Hospitals"], ent["Google Ads budget"], "approved", 0.93, "d1:5", NOW, stated("2026-11-12"), None, DOC_TS)
    pipe.ent = ent
    return pipe


def snapshot(g):
    return {(g.entities[r["head"]]["name"], r["type"], g.entities[r["tail"]]["name"], r["status"], r["valid_till"]) for r in g.rels.values()}


def rel(g, h, t, typ, **kw):
    base = dict(type=typ, status="active", valid_from=None, valid_from_basis="unknown", valid_from_precision=None, valid_till=None,
                created_at=NOW, updated_at=NOW, confidence=0.9, sources=["d1:0"], evidence_count=2)
    base.update(kw)
    return g.add_rel(h, t, **base)


def main() -> int:
    before = snapshot(build_clean().g)
    pipe = build_clean()
    g, E = pipe.g, pipe.ent
    inj = {}

    # ---- inject known defects ----
    dup = g.create_entity("person", "Amit Rao", NOW, given="amit", family="rao")       # fake duplicate
    g.add_alias("amit rao", dup["id"], "full"); g.add_alias("rao", dup["id"], "family")
    g.add_mention("d1:dup", "d1", "Amit Rao", (1, 2), "d1#0", DOC_TS, 0.9, "person", "Amit Rao")
    g.resolve_mention("d1:dup", dup["id"], 0.9, "injected", NOW)
    rel(g, dup["id"], E["Docfyn"], "sent to", sources=["d1:dup"])
    inj["impossible_dates"] = rel(g, E["Sunita Rao"], E["Docfyn"], "sent to", valid_from="2026-09-01", valid_from_basis="stated",
                                  valid_till="2026-01-01")["id"]                       # wrong dates
    orphan = g.create_entity("person", "Lonely Person", NOW)                           # deleted edges -> orphan
    g.add_mention("d1:orph", "d1", "Lonely Person", (3, 5), "d1#0", DOC_TS, 0.9, "person", "Lonely Person")
    g.resolve_mention("d1:orph", orphan["id"], 0.9, "injected", NOW)
    inj["contradiction"] = rel(g, E["Heritage Hospitals"], E["Google Ads budget"], "rejected", valid_from="2026-11-12",
                               valid_from_basis="stated", confidence=0.8, sources=["d1:5"])["id"]      # contradictory fact
    inj["two_current"] = rel(g, E["Priya Sharma"], E["Acme Digital"], "works at", valid_from="2026-11-01",
                             valid_from_basis="stated", confidence=0.95)["id"]                        # 2 current employers
    inj["weak"] = rel(g, E["Amit Rao"], E["Google Ads budget"], "approved", confidence=0.45, evidence_count=1,
                      sources=["d1:3"])["id"]                                                         # ungrounded weak fact
    inj["schema"] = rel(g, E["Docfyn"], E["Amit Rao"], "works at", valid_from="2026-02-01", valid_from_basis="stated",
                        sources=["d1:1"])["id"]                                                       # org works at person

    # ---- heal ----
    h = Healer(pipe, mode="auto_medium")
    h.run()
    detected = {i["kind"] for i in g.issues.values()}
    auto_applied = sorted({c["action"] for c in g.changesets if c["actor"] == "healer"})
    h.approve_all()                                    # a human accepts every proposal in the review queue
    h.run()

    R = g.rels
    checks = {
        "duplicate entity merged": g.entities[dup["id"]]["status"] == "merged" or g.entities[E["Amit Rao"]]["status"] == "merged",
        "impossible dates cleared": R[inj["impossible_dates"]]["valid_till"] is None,
        "orphan detected (no source text -> review/isolated)": any(i["kind"] == "orphan" and i["targets"] == [orphan["id"]] for i in g.issues.values()),
        "contradiction quarantined": R[inj["contradiction"]]["status"] == "quarantined",
        "older employer closed (valid_till=2026-11-01)": R[inj["two_current"]]["valid_till"] is None and any(
            r["tail"] == E["Docfyn"] and r["type"] == "works at" and r["valid_till"] == "2026-11-01" for r in R.values()),
        "weak fact retracted": R[inj["weak"]]["status"] == "retracted",
        "schema violation retracted": R[inj["schema"]]["status"] == "retracted",
    }
    expected = {"duplicate", "impossible_dates", "orphan", "contradiction", "functional_conflict", "weak_fact", "schema_violation"}
    missing = expected - detected
    after = snapshot(g)
    # these two clean facts legitimately change state because of the injected conflicts (closed / quarantined)
    allowed = {("Priya Sharma", "works at", "Docfyn", "active", None),
               ("Heritage Hospitals", "approved", "Google Ads budget", "active", None)}
    broken = {f for f in before if f not in after and f not in allowed}

    print("Injected defect                                       fixed")
    for k, v in checks.items():
        print(f"  {k:52s} {'YES' if v else 'NO'}")
    print(f"Detector coverage: {len(expected) - len(missing)}/{len(expected)}  missing={sorted(missing)}")
    print(f"Auto-applied without a human: {auto_applied}")
    print(f"Clean facts broken by the healer: {len(broken)} {sorted(broken)}")
    cs = next((c for c in g.changesets if c["actor"] in ("healer", "human") and c["status"] == "applied" and c["id"] in h.snaps), None)
    ok_undo = bool(cs) and h.undo(cs["id"])
    print(f"Undo of '{cs['action'] if cs else None}': {'OK' if ok_undo else 'FAILED'}")
    ok = all(checks.values()) and not missing and not broken and ok_undo
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
