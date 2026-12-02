"""Run the full POC:  python run_demo.py [--model base|large|multi] [--heal-mode auto_medium] [--approve-all]

Pipeline (guide s.8/12/13/14) -> self-healing pass (s.15) -> metrics -> exports in ./output
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from kg_poc.config import Config
from kg_poc.healer import Healer
from kg_poc.metrics import evaluate_resolution, evaluate_triples, graph_metrics, predicted_triples, tune_thresholds
from kg_poc.pipeline import Pipeline
from kg_poc.preprocess import load_document
from kg_poc.profiles import refresh_summaries
from kg_poc.sample_data import GOLD, write_sample
from kg_poc.viz import build_html

MODELS = {"base": "knowledgator/gliner-relex-base-v1.0", "large": "knowledgator/gliner-relex-large-v1.0",
          "multi": "knowledgator/gliner-relex-multi-v1.0"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base", choices=MODELS)
    ap.add_argument("--data", default=None, help="folder of .eml/.txt/.pdf files (default: generated sample in ./data)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--heal-mode", default="auto_medium", choices=["detect_only", "propose_only", "auto_low", "auto_medium"])
    ap.add_argument("--approve-all", action="store_true", help="simulate a human approving every proposal in the review queue")
    ap.add_argument("--tune", action="store_true", help="tune per-relation thresholds against the sample gold set")
    a = ap.parse_args()

    cfg = Config(model_name=MODELS[a.model], heal_mode=a.heal_mode)
    out = Path(a.out) if a.out else cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data) if a.data else cfg.data_dir
    files = sorted(p for p in data.glob("*") if p.suffix.lower() in (".eml", ".txt", ".pdf")) if data.exists() else []
    if not files:
        files = write_sample(cfg.data_dir)
        (cfg.data_dir / "gold.json").write_text(json.dumps(GOLD, indent=1), encoding="utf-8")
        print(f"[data] wrote sample corpus to {cfg.data_dir}")

    pipe = Pipeline(cfg)
    print(f"[model] {cfg.model_name} | reasoner: {pipe.reasoner.name}")
    for f in files:
        doc = load_document(f)
        pipe.ingest(doc)
        print(f"[ingest] {f.name:16s} {doc.source:5s} ts={doc.ts[:10]} -> entities={len(pipe.g.live_entities())} facts={len(pipe.g.rels)}")
    refresh_summaries(pipe.g, pipe.emb, pipe._now(), 1, force=True)
    print("[stats]", dict(pipe.stats))

    healer = Healer(pipe)
    before = graph_metrics(pipe.g, pipe.labels, healer)
    print(f"[heal:{healer.mode}] before: orphan_rate={before['orphan_rate']} duplicate_rate={before['duplicate_rate']} "
          f"review={before['review_queue_size']}")
    summary = healer.run()
    print("[heal] ", json.dumps(summary))
    if a.approve_all:
        n = healer.approve_all()
        print(f"[review] human approved {n} proposals")
        healer.run()
    refresh_summaries(pipe.g, pipe.emb, pipe._now(), 1, force=True)
    after = graph_metrics(pipe.g, pipe.labels, healer)

    gold_p = cfg.data_dir / "gold.json"
    gold = json.loads(gold_p.read_text(encoding="utf-8")) if gold_p.exists() else None
    ev = {}
    if gold:
        ev["triples"] = evaluate_triples(predicted_triples(pipe.g), gold["triples"])
        ev["resolution"] = evaluate_resolution(pipe.g, gold["clusters"])
        if a.tune:
            ev["tuned_thresholds"] = tune_thresholds(pipe.raw_triples, gold["triples"])

    # ---------------- exports
    pipe.g.save_json(out / "graph.json")
    (out / "graph.cypher").write_text(pipe.g.export_cypher(pipe.emb.dim), encoding="utf-8")
    (out / "graph.ttl").write_text(pipe.g.export_turtle_star(), encoding="utf-8")
    pipe.labels.snapshot(out / "label_store")
    (out / "chunk_log.json").write_text(json.dumps(pipe.chunk_log, indent=1, default=str), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(dict(before=before, after=after, eval=ev, heal=summary), indent=1, default=str), encoding="utf-8")
    build_html(pipe.g, after, out / "graph.html")

    g = pipe.g
    print("\n=== Entities (current profile) ===")
    for e in sorted(g.live_entities(), key=lambda e: e["name"]):
        if e["status"] == "active":
            print(f"- {e['name']:22s} [{e['type']:12s}] {e['summary']}")
    print("\n=== Facts (valid_from -> valid_till, confidence, status) ===")
    for r in g.rels.values():
        if r["status"] != "retracted":
            print(f"- {g.entities[g.resolve_merged(r['head'])]['name']} -[{r['type']}]-> {g.entities[g.resolve_merged(r['tail'])]['name']}  "
                  f"{r.get('valid_from')} -> {r.get('valid_till')}  conf={r['confidence']:.2f}  {r['status']}")
    print("\n=== Review queue ===")
    for i, it in enumerate(g.review):
        if it["status"] == "open":
            print(f"- [{i}] {it['kind']}: {it.get('proposal', {}).get('action') or it.get('text') or it.get('head')}")
    print("\n=== Metrics (after) ===")
    print(json.dumps({k: v for k, v in after.items()}, indent=1, default=str))
    if ev:
        print("=== Evaluation on sample gold set ===")
        print(json.dumps(ev, indent=1))
    print(f"\nOutputs written to {out}  (graph.html, graph.json, graph.cypher, graph.ttl, metrics.json)")


if __name__ == "__main__":
    main()
