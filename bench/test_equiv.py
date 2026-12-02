"""Proof that the lookup indexes change speed only: ingest the same passages with the original full-scan lookups and with the
new indexes (identical cached GLiNER outputs) and compare the resulting graphs structurally.

  python -m bench.test_equiv --dataset hotpotqa --passages 300
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

warnings.filterwarnings("ignore")
from .accel import CachedExtractor, graph_signature  # noqa: E402
from .common import RESULTS, Timer  # noqa: E402
from .kg_index import KGIndex  # noqa: E402
from .run_rag import load_dataset  # noqa: E402

from kg_poc.config import Config  # noqa: E402
from kg_poc.util import Embedder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("--passages", type=int, default=300)
    a = ap.parse_args()
    _, passages = load_dataset(a.dataset, 100, 0)
    units = [dict(id=p["id"], text=f"{p['title']}. {p['text']}") for p in passages][: a.passages]
    cfg = Config(fallback_on_isolated=False, fallback_enabled=False, chunk_words=250)
    ext = CachedExtractor(cfg.model_name)
    emb = Embedder(cfg.embed_model)
    out = {}
    t = time.perf_counter()
    KGIndex(units, ext, emb, timer=Timer(), cfg=Config(**cfg.__dict__), use_index=True)      # priming pass: fills the extraction cache
    ext.save()
    print(f"prime (cold GLiNER) {time.perf_counter() - t:.0f}s  extractor hits/misses {ext.hits}/{ext.misses}")
    for name, use_index in (("legacy_scan", False), ("indexed", True)):
        timer = Timer()
        t = time.perf_counter()
        kg = KGIndex(units, ext, emb, timer=timer, cfg=Config(**cfg.__dict__), use_index=use_index)
        secs = time.perf_counter() - t
        sig = graph_signature(kg.pipe.g)
        res = timer.report().get("entity_resolution", {})
        out[name] = dict(total_ingest_s=round(secs, 1), entity_resolution_s=res.get("seconds"), signature=sig)
        print(name, out[name])
        ext.save()
    same = out["legacy_scan"]["signature"] == out["indexed"]["signature"]
    out["identical_graph"] = same
    out["resolution_speedup"] = round(out["legacy_scan"]["entity_resolution_s"] / max(out["indexed"]["entity_resolution_s"], 1e-9), 2)
    out["ingest_speedup"] = round(out["legacy_scan"]["total_ingest_s"] / max(out["indexed"]["total_ingest_s"], 1e-9), 2)
    out["extractor"] = dict(hits=ext.hits, misses=ext.misses)
    print("IDENTICAL GRAPH:", same, "| resolution speedup", out["resolution_speedup"], "| ingest speedup", out["ingest_speedup"])
    (RESULTS / "equivalence_test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
