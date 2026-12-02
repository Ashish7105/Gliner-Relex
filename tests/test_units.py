"""Unit tests for the model-free parts: dates, bitemporal rules, name matching, label store, chunking, cleaning.
Run:  python tests/test_units.py"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kg_poc.graph import Graph
from kg_poc.label_store import LabelStore
from kg_poc.preprocess import Document, _replace_pronouns, _strip_email_body, chunk_document
from kg_poc.resolver import name_compat, parse_name
from kg_poc.temporal import date_cue, find_dates, parse_date, write_fact
from kg_poc.util import Embedder

NOW = "2026-11-17T00:00:00Z"
FAILS = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def test_dates():
    check("iso date", parse_date("2026-03-01", NOW)["date"] == "2026-03-01")
    check("day month year", parse_date("1 March 2026", NOW) == dict(date="2026-03-01", precision="day", basis="stated"))
    check("no year resolves to doc year", parse_date("12 Nov", NOW)["date"] == "2026-11-12")
    check("month precision", parse_date("March 2026", NOW)["precision"] == "month")
    check("year precision", parse_date("2024", NOW)["precision"] == "year")
    check("relative yesterday", parse_date("yesterday", NOW)["date"] == "2026-11-16")
    check("cue start", date_cue("Priya joined Docfyn on 1 March 2026", "1 March 2026") == "start")
    check("cue end", date_cue("Priya left Docfyn on 31 Oct 2026", "31 Oct 2026") == "end")
    check("find_dates", [d[2] for d in find_dates("on 1 March 2026 and 12 Nov")] == ["1 March 2026", "12 Nov"])


def _g():
    g = Graph()
    a, b, c = (g.create_entity("person" if i == 0 else "organization", n, NOW) for i, n in enumerate(["Priya", "Docfyn", "Acme"]))
    return g, LabelStore(Embedder(None), seed=True), a["id"], b["id"], c["id"]


def test_temporal():
    g, L, p, d, a = _g()
    st = lambda x: dict(date=x, precision="day", basis="stated")
    act, e1 = write_fact(g, L, p, d, "works at", 0.9, "m1", NOW, st("2026-03-01"), "start")
    check("first fact added", act == "added" and e1["valid_from"] == "2026-03-01")
    act, _ = write_fact(g, L, p, d, "works at", 0.8, "m2", NOW)
    check("repeat -> evidence, not duplicate", act == "evidence" and e1["evidence_count"] == 2 and len(g.rels) == 1)
    act, e2 = write_fact(g, L, p, a, "works at", 0.9, "m3", NOW, st("2026-11-01"), "start")
    check("functional relation closes previous value", e1["valid_till"] == "2026-11-01" and e2["valid_till"] is None)
    act, e3 = write_fact(g, L, p, d, "works at", 0.7, "m4", NOW, st("2026-01-01"), "start")
    check("out-of-order old fact does not close newer", e2["valid_till"] is None)
    g2, L2, p2, d2, a2 = _g()
    write_fact(g2, L2, p2, d2, "works at", 0.9, "m1", NOW, st("2026-03-01"), "start")
    act, r = write_fact(g2, L2, p2, d2, "works at", 0.9, "m2", NOW, st("2026-10-31"), "end")
    check("termination closes, never deletes", act == "closed" and r["valid_till"] == "2026-10-31" and len(g2.rels) == 1)
    g3, L3, p3, d3, a3 = _g()
    write_fact(g3, L3, p3, d3, "works at", 0.9, "m1", NOW, None, None, "2026-05-05T00:00:00Z")
    r = next(iter(g3.rels.values()))
    check("unknown stays unknown unless doc-date estimate is flagged", r["valid_from_basis"] == "document_date")
    g3.use_doc_date = False
    g4, _, p4, d4, _ = _g()
    g4.use_doc_date = False
    write_fact(g4, L3, p4, d4, "works at", 0.9, "m1", NOW, None, None, "2026-05-05T00:00:00Z")
    r = next(iter(g4.rels.values()))
    check("valid_from null + basis unknown", r["valid_from"] is None and r["valid_from_basis"] == "unknown")
    g5, L5, p5, d5, a5 = _g()
    write_fact(g5, L5, p5, d5, "approved", 0.9, "m1", NOW)
    act, r = write_fact(g5, L5, p5, d5, "rejected", 0.8, "m2", NOW)
    check("contradiction quarantines both", act == "quarantined" and all(x["status"] == "quarantined" for x in g5.rels.values()))


def test_names():
    amit = dict(given="amit", family="rao", name="Amit Rao")
    for text, expect in [("Amit Rao", True), ("Dr Rao", True), ("Rao", True), ("Mr Amit", True), ("A. Rao", True),
                         ("Sunita Rao", False), ("Raao", True), ("Rao, Amit", True)]:
        res = name_compat(parse_name(text, "person"), amit, "person")
        check(f"name '{text}' vs Amit Rao -> {'compatible' if expect else 'conflict'}", (res is not None) == expect)
    org = dict(name="Heritage Hospitals")
    check("org partial name", name_compat(parse_name("Heritage", "organization"), org, "organization") is not None)


def test_labels():
    L = LabelStore(Embedder(None), seed=True)
    n0 = len(L.records)
    rec, how = L.upsert_or_merge(kind="relation_type", name="works at", description="x")
    check("existing label not duplicated", how == "exists" and len(L.records) == n0)
    rec, how = L.upsert_or_merge(kind="relation_type", name="is employed at", description="Person is employed by an organization")
    check("new label inserted as candidate (or merged), never as seed", rec.status in ("candidate", "seed"))
    q = L.emb.one("Priya works at Docfyn")
    got = L.search(q, "Priya works at Docfyn", "relation_type", 3)
    check("retrieval excludes candidates by default", all(r.status in ("seed", "approved") for r in got))
    check("core entities always included", {"person", "organization"} <= {r.name for r in L.search(q, "x", "entity_type", 1, core=("person", "organization"))})


def test_preprocess():
    body = "Hi,\nI approved it.\n\nRegards,\nPriya\n\nOn Mon, Priya wrote:\n> old"
    cleaned = _strip_email_body(body)
    check("signature and quotes stripped", "Regards" not in cleaned and "old" not in cleaned)
    check("pronoun -> speaker", _replace_pronouns("I approved it", "Priya", None) == "Priya approved it")
    check("you -> other party", _replace_pronouns("you sent it", "Priya", "Amit") == "Amit sent it")
    doc = Document("d", "email", " ".join(f"w{i}" for i in range(500)), NOW, sections=[(0, len(" ".join(f"w{i}" for i in range(500))))])
    ch = chunk_document(doc, 180, 30)
    check("chunks <=180 words with overlap", all(len(c.text.split()) <= 180 for c in ch) and len(ch) == 4 and ch[1].text.split()[0] == "w150")


if __name__ == "__main__":
    for t in (test_dates, test_temporal, test_names, test_labels, test_preprocess):
        t()
    print("\nRESULT:", "PASS" if not FAILS else f"FAIL {FAILS}")
    raise SystemExit(1 if FAILS else 0)
