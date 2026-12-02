"""Knowledge-base RAG benchmark (HippoRAG protocol): HotpotQA / MuSiQue / 2WikiMultiHopQA.
Retrieval metrics (Recall@k of supporting passages) cost zero LLM tokens; answer quality (EM/F1) is run on a small subset.

  python -m bench.run_rag --dataset hotpotqa --n 100 --nqa 20
"""
from __future__ import annotations

import argparse
import json
import random
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from .common import (DATA, QA_SYSTEM, RESULTS, BM25, Groq, Timer, best_over, em_score, f1_score, qa_prompt, recall_at_k, rrf, topk)  # noqa: E402
from .kg_index import KGIndex  # noqa: E402

from kg_poc.config import Config  # noqa: E402
from kg_poc.extractor import GlinerExtractor  # noqa: E402
from kg_poc.util import Embedder  # noqa: E402


def load_dataset(name: str, n: int, extra_distractors: int, seed: int = 0):
    q = json.load(open(DATA / f"hipporag_{name}.json", encoding="utf-8"))
    corpus = json.load(open(DATA / f"hipporag_{name}_corpus.json", encoding="utf-8"))
    rnd = random.Random(seed)
    rnd.shuffle(q)
    q = q[:n]
    passages, seen = [], {}

    def add(title, text):
        k = (title, text[:80])
        if k not in seen:
            seen[k] = len(passages)
            passages.append(dict(id=f"p{len(passages)}", title=title, text=text))
        return seen[k]

    items = []
    for x in q:
        if name == "musique":
            if not x.get("answerable", True):
                continue
            for p in x["paragraphs"]:
                add(p["title"], p["paragraph_text"])
            gold = {p["title"] for p in x["paragraphs"] if p["is_supporting"]}
            golds = [x["answer"]] + list(x.get("answer_aliases") or [])
        else:
            for title, sents in x["context"]:
                add(title, " ".join(sents))
            gold = {t for t, _ in x["supporting_facts"]}
            golds = [x["answer"]]
        items.append(dict(question=x["question"], gold_titles=gold, answers=golds))
    pool = [c for c in corpus if (c["title"], c["text"][:80]) not in seen]
    rnd.shuffle(pool)
    for c in pool[:extra_distractors]:
        add(c["title"], c["text"])
    return items, passages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hotpotqa", "musique", "2wikimultihopqa"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--nqa", type=int, default=20)
    ap.add_argument("--distractors", type=int, default=0)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--model", default="knowledgator/gliner-relex-base-v1.0")
    ap.add_argument("--keep-fallback", action="store_true", help="keep the isolated-entity fallback (2nd GLiNER pass)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    timer = Timer()
    items, passages = load_dataset(a.dataset, a.n, a.distractors)
    print(f"[{a.dataset}] questions={len(items)} passages={len(passages)}")
    cfg = Config(model_name=a.model, fallback_on_isolated=a.keep_fallback, fallback_enabled=a.keep_fallback, chunk_words=250)
    t0 = time.perf_counter()
    ext = GlinerExtractor(cfg.model_name)
    emb = Embedder(cfg.embed_model)
    load_seconds = time.perf_counter() - t0
    timer.wrap(ext, "run", "gliner_inference")
    timer.wrap(emb, "encode", "embedding")

    units = [dict(id=p["id"], text=f"{p['title']}. {p['text']}") for p in passages]
    t0 = time.perf_counter()
    kg = KGIndex(units, ext, emb, timer=timer, cfg=cfg)
    ingest_seconds = time.perf_counter() - t0
    print(f"[ingest] {ingest_seconds:.0f}s for {len(units)} passages -> {kg.stats}")
    dense = kg.dense
    bm = BM25([u["text"] for u in units])
    titles = [p["title"] for p in passages]

    systems = ["dense", "bm25", "dense+bm25", "ours_graph", "ours_hybrid", "ours_full"]
    ranked: dict[str, list[list[int]]] = {s: [] for s in systems}
    lat = {s: 0.0 for s in systems}
    for it in items:
        qv = emb.one(it["question"])
        ds = dense @ qv
        t = time.perf_counter(); r_d = topk(ds, 50); lat["dense"] += time.perf_counter() - t
        t = time.perf_counter(); bs = bm.scores(it["question"]); r_b = topk(bs, 50); lat["bm25"] += time.perf_counter() - t
        t = time.perf_counter(); r_db = rrf([r_d, r_b])[:50]; lat["dense+bm25"] += time.perf_counter() - t
        t = time.perf_counter()
        seeds = kg.link_query(it["question"])
        pr = kg.ppr(seeds, ds)
        r_g = topk(pr + 1e-9 * ds, 50) if seeds else r_d
        lat["ours_graph"] += time.perf_counter() - t
        t = time.perf_counter()
        r_h = rrf([r_d, r_g])[:50] if seeds else r_d
        lat["ours_hybrid"] += time.perf_counter() - t + (lat["ours_graph"] - lat["ours_graph"])
        r_f = rrf([r_d, r_b, r_g])[:50] if seeds else r_db
        for s, r in zip(systems, [r_d, topk(bs, 50), r_db, r_g, r_h, r_f]):
            ranked[s].append(r)
        it["linked_entities"] = len(seeds)
    # graph-based systems also pay the query-time entity extraction + PPR
    for s in ("ours_hybrid", "ours_full"):
        lat[s] += lat["ours_graph"]

    ret = {}
    for s in systems:
        row = {}
        for k in (2, 5, 10):
            row[f"R@{k}"] = round(float(np.mean([recall_at_k([titles[i] for i in r], it["gold_titles"], k)
                                                 for r, it in zip(ranked[s], items)])), 4)
        row["ms_per_query"] = round(1000 * lat[s] / len(items), 1)
        ret[s] = row
        print(f"  {s:12s} {row}")
    linked = float(np.mean([it["linked_entities"] > 0 for it in items]))

    # ------------------------------------------------------------------ answer quality (LLM tokens)
    qa = {}
    if a.nqa > 0:
        llm = Groq()
        for sysname in ("dense+bm25", "ours_full", "oracle"):
            f1s, ems, toks = [], [], 0
            llm.stats.clear()
            for qi in range(min(a.nqa, len(items))):
                it = items[qi]
                if sysname == "oracle":
                    ctx = [units[i]["text"] for i, p in enumerate(passages) if p["title"] in it["gold_titles"]][:4]
                else:
                    ctx = [units[i]["text"] for i in ranked[sysname][qi][: a.k]]
                ans, u = llm.chat(QA_SYSTEM, qa_prompt(it["question"], ctx, 500), max_tokens=40)
                f1s.append(best_over(f1_score, ans, it["answers"])); ems.append(best_over(em_score, ans, it["answers"]))
            llm.save()
            qa[sysname] = dict(n=len(f1s), EM=round(float(np.mean(ems)), 3), F1=round(float(np.mean(f1s)), 3),
                               prompt_tokens=llm.stats["prompt_tokens"], completion_tokens=llm.stats["completion_tokens"],
                               reasoning_tokens=llm.stats["reasoning_tokens"],
                               tokens_per_question=round((llm.stats["prompt_tokens"] + llm.stats["completion_tokens"]) / max(len(f1s), 1), 1))
            print(f"  QA {sysname:11s} {qa[sysname]}")

    out = dict(dataset=a.dataset, questions=len(items), passages=len(passages), k=a.k, model=a.model,
               load_seconds=round(load_seconds, 1), ingest_seconds=round(ingest_seconds, 1),
               ingest_ms_per_passage=round(1000 * ingest_seconds / len(units), 1), graph=kg.stats,
               query_entity_link_rate=round(linked, 3), retrieval=ret, qa=qa, profile=timer.report(),
               pipeline_stats=dict(kg.pipe.stats))
    (RESULTS / f"rag_{a.dataset}{a.tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", RESULTS / f"rag_{a.dataset}{a.tag}.json")


if __name__ == "__main__":
    main()
