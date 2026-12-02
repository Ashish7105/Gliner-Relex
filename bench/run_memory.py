"""User-memory benchmarks: LoCoMo (long multi-session conversations) and LongMemEval-oracle.
Each dialogue turn is a retrievable unit; our system turns turns into a graph (GLiNER-Relex) and retrieves with PPR + dense.
Retrieval metric: Recall@k of the gold evidence turns (zero LLM tokens).  Answer metric: F1 (LoCoMo) / LLM-judge (LongMemEval).

  python -m bench.run_memory --bench locomo --convs 2 --nqa 60
  python -m bench.run_memory --bench lme --n 24
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import warnings
from collections import defaultdict
from datetime import datetime

import numpy as np

warnings.filterwarnings("ignore")
from .common import (DATA, QA_SYSTEM, RESULTS, BM25, Groq, Timer, best_over, em_score, f1_score, qa_prompt, recall_at_k, rrf, topk)  # noqa: E402
from .kg_index import KGIndex  # noqa: E402

from kg_poc.config import Config  # noqa: E402
from kg_poc.extractor import GlinerExtractor  # noqa: E402
from kg_poc.preprocess import _replace_pronouns  # noqa: E402
from kg_poc.util import Embedder  # noqa: E402

SYSTEMS = ["dense", "bm25", "dense+bm25", "ours_graph", "ours_full"]
CATS = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def rank_systems(kg: KGIndex, bm: BM25, emb, question: str, lat: dict) -> dict[str, list[int]]:
    qv = emb.one(question)
    ds = kg.dense @ qv
    t = time.perf_counter(); r_d = topk(ds, 50); lat["dense"] += time.perf_counter() - t
    t = time.perf_counter(); r_b = topk(bm.scores(question), 50); lat["bm25"] += time.perf_counter() - t
    t = time.perf_counter(); r_db = rrf([r_d, r_b])[:50]; lat["dense+bm25"] += time.perf_counter() - t
    t = time.perf_counter()
    seeds = kg.link_query(question)
    pr = kg.ppr(seeds, ds)
    r_g = topk(pr + 1e-9 * ds, 50) if seeds else r_d
    r_f = rrf([r_d, r_b, r_g])[:50] if seeds else r_db
    lat["ours_graph"] += time.perf_counter() - t
    lat["ours_full"] += time.perf_counter() - t
    return {"dense": r_d, "bm25": topk(bm.scores(question), 50), "dense+bm25": r_db, "ours_graph": r_g, "ours_full": r_f}


def parse_locomo_date(s: str) -> str:
    m = re.search(r"(\d{1,2}:\d{2}\s*[ap]m) on (\d{1,2}) (\w+),? (\d{4})", s)
    try:
        return datetime.strptime(f"{m.group(2)} {m.group(3)} {m.group(4)}", "%d %B %Y").strftime("%Y-%m-%dT00:00:00Z")
    except Exception:
        return "2023-01-01T00:00:00Z"


def locomo_units(conv: dict):
    c = conv["conversation"]
    a, b = c["speaker_a"], c["speaker_b"]
    units, display = [], []
    for k in sorted([k for k in c if re.fullmatch(r"session_\d+", k)], key=lambda x: int(x.split("_")[1])):
        date = c.get(f"{k}_date_time", "")
        ts = parse_locomo_date(date)
        for t in c[k]:
            other = b if t["speaker"] == a else a
            txt = t["text"] + (f" [shares a photo: {t['blip_caption']}]" if t.get("blip_caption") else "")
            units.append(dict(id=t["dia_id"], text=f"{t['speaker']}: {_replace_pronouns(txt, t['speaker'], other)}", ts=ts, speaker=t["speaker"]))
            display.append(f"[{date}] {t['speaker']}: {txt}")
    return units, display


def build(units, display, ext, emb, cfg, timer):
    # dense/BM25 baselines index the display text (with date) - the same text the LLM will see
    t0 = time.perf_counter()
    kg = KGIndex(units, ext, emb, timer=timer, cfg=cfg, dense_vecs=emb.encode(display))
    bm = BM25(display)
    return kg, bm, time.perf_counter() - t0


def run_locomo(a, ext, emb, cfg, timer):
    data = json.load(open(DATA / "locomo10.json", encoding="utf-8"))[: a.convs]
    per_conv, all_items = [], []
    for ci, conv in enumerate(data):
        units, display = locomo_units(conv)
        print(f"[locomo conv {ci}] turns={len(units)} qa={len(conv['qa'])}")
        kg, bm, secs = build(units, display, ext, emb, cfg, timer)
        print(f"  ingest {secs:.0f}s ({1000 * secs / len(units):.0f} ms/turn) {kg.stats}")
        ids = [u["id"] for u in units]
        lat = defaultdict(float)
        rows = []
        for q in conv["qa"]:
            if q["category"] not in CATS:
                continue
            gold = set(q["evidence"])
            rk = rank_systems(kg, bm, emb, q["question"], lat)
            rows.append(dict(conv=ci, q=q["question"], ans=str(q["answer"]), cat=q["category"], gold=gold,
                             ranked={s: [ids[i] for i in r[:20]] for s, r in rk.items()}, display={s: [display[i] for i in r[:20]] for s, r in rk.items()}))
        per_conv.append(dict(conv=ci, turns=len(units), ingest_seconds=round(secs, 1), graph=kg.stats, queries=len(rows),
                             ms_per_query={s: round(1000 * lat[s] / max(len(rows), 1), 1) for s in SYSTEMS}))
        all_items += rows
    return per_conv, all_items


def run_lme(a, ext, emb, cfg, timer):
    data = json.load(open(DATA / "longmemeval_oracle.json", encoding="utf-8"))
    rnd = random.Random(0)
    by = defaultdict(list)
    for x in data:
        if not x["question_id"].endswith("_abs"):
            by[x["question_type"]].append(x)
    per_type = max(1, a.n // len(by))
    picks = []
    for t, xs in sorted(by.items()):
        rnd.shuffle(xs)
        picks += xs[:per_type]
    per_conv, items = [], []
    for qi, x in enumerate(picks):
        units, display = [], []
        for sid, date, sess in zip(x["haystack_session_ids"], x["haystack_dates"], x["haystack_sessions"]):
            ts = datetime.strptime(date[:10], "%Y/%m/%d").strftime("%Y-%m-%dT00:00:00Z")
            for ti, t in enumerate(sess):
                who = "User" if t["role"] == "user" else "Assistant"
                body = t["content"].strip()
                units.append(dict(id=f"{sid}:{ti}", text=f"{who}: {_replace_pronouns(body, who, None) if who == 'User' else body}", ts=ts,
                                  gold=bool(t.get("has_answer"))))
                display.append(f"[{date}] {who}: {body}")
        kg, bm, secs = build(units, display, ext, emb, cfg, timer)
        ids = [u["id"] for u in units]
        gold = {u["id"] for u in units if u["gold"]}
        lat = defaultdict(float)
        rk = rank_systems(kg, bm, emb, x["question"], lat)
        items.append(dict(q=x["question"], ans=x["answer"], cat=x["question_type"], qdate=x["question_date"], gold=gold,
                          ranked={s: [ids[i] for i in r[:20]] for s, r in rk.items()}, display={s: [display[i] for i in r[:20]] for s, r in rk.items()}))
        per_conv.append(dict(q=qi, type=x["question_type"], turns=len(units), ingest_seconds=round(secs, 1), entities=kg.stats["entities"]))
        print(f"[lme {qi + 1}/{len(picks)}] {x['question_type']:24s} turns={len(units):3d} gold={len(gold)} ingest={secs:.0f}s")
    return per_conv, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["locomo", "lme"])
    ap.add_argument("--convs", type=int, default=2)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--nqa", type=int, default=60)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--model", default="knowledgator/gliner-relex-base-v1.0")
    a = ap.parse_args()

    timer = Timer()
    cfg = Config(model_name=a.model, fallback_on_isolated=False, fallback_enabled=False, chunk_words=250)
    t0 = time.perf_counter()
    ext = GlinerExtractor(cfg.model_name)
    emb = Embedder(cfg.embed_model)
    load_seconds = time.perf_counter() - t0
    timer.wrap(ext, "run", "gliner_inference")
    timer.wrap(emb, "encode", "embedding")

    t0 = time.perf_counter()
    per_conv, items = run_locomo(a, ext, emb, cfg, timer) if a.bench == "locomo" else run_lme(a, ext, emb, cfg, timer)
    build_total = time.perf_counter() - t0

    ret = {}
    for s in SYSTEMS:
        row = {}
        for k in (3, 5, 8, 10):
            row[f"R@{k}"] = round(float(np.mean([recall_at_k(it["ranked"][s], it["gold"], k) for it in items if it["gold"]])), 4)
        by = defaultdict(list)
        for it in items:
            if it["gold"]:
                by[it["cat"]].append(recall_at_k(it["ranked"][s], it["gold"], a.k))
        row[f"R@{a.k}_by_category"] = {(CATS.get(c, c)): round(float(np.mean(v)), 3) for c, v in sorted(by.items(), key=lambda x: str(x[0]))}
        ret[s] = row
        print(f"  {s:12s} {row}")

    # ------------------------------------------------------------------ answer quality
    qa = {}
    nqa = a.nqa if a.bench == "locomo" else len(items)
    if nqa > 0:
        llm = Groq()
        rnd = random.Random(1)
        pool = defaultdict(list)
        for i, it in enumerate(items):
            pool[it["cat"]].append(i)
        sel = []
        per = max(1, nqa // len(pool))
        for c, idx in sorted(pool.items(), key=lambda x: str(x[0])):
            rnd.shuffle(idx); sel += idx[:per]
        for sysname in ("dense+bm25", "ours_full"):
            llm.stats.clear()
            scores = defaultdict(list)
            try:
                for i in sel:
                    it = items[i]
                    ctx = it["display"][sysname][: a.k]
                    if a.bench == "locomo":
                        ans, _ = llm.chat(QA_SYSTEM, qa_prompt(it["question"] if "question" in it else it["q"], ctx, 450), max_tokens=40)
                        s = best_over(f1_score, ans, [it["ans"]])
                        scores[it["cat"]].append(s)
                    else:
                        sysm = ("Answer the question using the chat snippets (each has its date). Reply in one short sentence. "
                                "If the snippets do not contain the answer, reply: unknown")
                        ans, _ = llm.chat(sysm, qa_prompt(f"{it['q']} (today is {it['qdate']})", ctx, 600), max_tokens=60)
                        j, _ = llm.chat("You grade answers. Reply only 'yes' or 'no'.",
                                        f"Question: {it['q']}\nCorrect answer: {it['ans']}\nResponse: {ans}\nDoes the response contain the correct answer?", max_tokens=5)
                        scores[it["cat"]].append(float(j.lower().startswith("yes")))
            except RuntimeError as exc:   # Groq daily token cap: keep what we have, mark this system incomplete
                llm.save()
                qa[sysname] = dict(n=0, error=str(exc)[:160])
                print(f"  QA {sysname}: STOPPED - {str(exc)[:120]}")
                continue
            llm.save()
            allv = [v for vs in scores.values() for v in vs]
            qa[sysname] = dict(n=len(allv), score=round(float(np.mean(allv)), 3),
                               by_category={(CATS.get(c, c)): round(float(np.mean(v)), 3) for c, v in scores.items()},
                               prompt_tokens=llm.stats["prompt_tokens"], completion_tokens=llm.stats["completion_tokens"],
                               reasoning_tokens=llm.stats["reasoning_tokens"],
                               tokens_per_question=round((llm.stats["prompt_tokens"] + llm.stats["completion_tokens"]) / max(len(allv), 1), 1))
            print(f"  QA {sysname:11s} {qa[sysname]}")

    out = dict(bench=a.bench, k=a.k, model=a.model, load_seconds=round(load_seconds, 1), build_seconds=round(build_total, 1),
               items=len(items), per_conv=per_conv, retrieval=ret, qa=qa, profile=timer.report())
    (RESULTS / f"memory_{a.bench}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("saved", RESULTS / f"memory_{a.bench}.json")


if __name__ == "__main__":
    main()
