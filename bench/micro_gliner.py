"""GLiNER-Relex inference micro-benchmark on identical inputs: per-call vs batched, fp32 vs fp16.
For every variant we also measure how much the extracted entities / relations differ from the per-call fp32 reference.

  python -m bench.micro_gliner --passages 96
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import torch

warnings.filterwarnings("ignore")
from .common import RESULTS  # noqa: E402
from .run_rag import load_dataset  # noqa: E402

ENT = ["person", "organization", "location", "date", "event", "product", "work of art", "other"]
REL = ["works at", "located in", "member of", "born in", "has role", "sent to", "reports to", "manages", "approved", "scheduled for"]


def sig(ents, rels):
    e = {(x["start"], x["end"], x["label"]) for x in ents}
    r = {(x["head"]["start"], x["head"]["end"], x["tail"]["start"], x["tail"]["end"], x["relation"]) for x in rels}
    return e, r


def run(model, texts, batch):
    t = time.perf_counter()
    out = []
    if batch == 1:
        for x in texts:
            en, re_ = model.inference(texts=[x], labels=ENT, relations=REL, threshold=0.4, relation_threshold=0.35, flat_ner=True, return_relations=True)
            out.append((en[0], re_[0]))
    else:
        en, re_ = model.inference(texts=texts, labels=ENT, relations=REL, threshold=0.4, relation_threshold=0.35, flat_ner=True,
                                  return_relations=True, batch_size=batch)
        out = list(zip(en, re_))
    torch.cuda.synchronize()
    return out, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passages", type=int, default=96)
    ap.add_argument("--model", default="knowledgator/gliner-relex-base-v1.0")
    a = ap.parse_args()
    _, passages = load_dataset("hotpotqa", 100, 0)
    texts = [f"{p['title']}. {p['text']}" for p in passages][: a.passages]
    from gliner import GLiNER
    model = GLiNER.from_pretrained(a.model)
    model.to("cuda"); model.eval()
    run(model, texts[:4], 1)                                   # warm-up
    res = {}
    ref, t_ref = run(model, texts, 1)
    ref_sig = [sig(*x) for x in ref]
    res["fp32 per-call"] = dict(seconds=round(t_ref, 2), ms_per_passage=round(1000 * t_ref / len(texts), 1), entity_agreement=1.0, relation_agreement=1.0)
    print("fp32 per-call", res["fp32 per-call"])

    def compare(out):
        ea = ra = 0.0
        for (e1, r1), (e2, r2) in zip(ref_sig, [sig(*x) for x in out]):
            ea += len(e1 & e2) / max(len(e1 | e2), 1)
            ra += len(r1 & r2) / max(len(r1 | r2), 1)
        return round(ea / len(ref_sig), 4), round(ra / len(ref_sig), 4)

    for b in (4, 8, 16):
        out, t = run(model, texts, b)
        ea, ra = compare(out)
        res[f"fp32 batch={b}"] = dict(seconds=round(t, 2), ms_per_passage=round(1000 * t / len(texts), 1), entity_agreement=ea, relation_agreement=ra)
        print(f"fp32 batch={b}", res[f"fp32 batch={b}"])
    model.half()
    run(model, texts[:4], 1)
    for b in (1, 8, 16):
        out, t = run(model, texts, b)
        ea, ra = compare(out)
        res[f"fp16 batch={b}"] = dict(seconds=round(t, 2), ms_per_passage=round(1000 * t / len(texts), 1), entity_agreement=ea, relation_agreement=ra)
        print(f"fp16 batch={b}", res[f"fp16 batch={b}"])
    res["peak_vram_mb"] = torch.cuda.max_memory_allocated() // 2 ** 20
    (RESULTS / "micro_gliner.json").write_text(json.dumps(dict(model=a.model, passages=len(texts), results=res), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
