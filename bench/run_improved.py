"""Improved-system experiments over all five benchmarks (retrieval metrics only: zero LLM tokens).

Builds each benchmark's knowledge graph once (GLiNER outputs and embeddings are cached on disk), then evaluates:
  * embedders        MiniLM-L6  vs  Jina v5 text-small            (dense baseline and graph-fused system)
  * query linking    gliner | alias (no model) | alias+gliner | union      + seed quality (coverage / hit / precision)
  * temporal fallback  questions with a time cue fall back to dense+BM25
  * PPR / fusion tuning   grid searched on the DEV half of the questions, reported on the TEST half
  * speed            ingest profile with the indexed resolver

  python -m bench.run_improved --datasets hotpotqa 2wikimultihopqa musique locomo lme
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import time
import warnings
import zlib
from collections import defaultdict
from datetime import datetime

import numpy as np

warnings.filterwarnings("ignore")
from .accel import CachedExtractor, Retriever, graph_signature  # noqa: E402
from .common import DATA, RESULTS, BM25, Timer, recall_at_k, rrf, topk  # noqa: E402
from .kg_index import KGIndex  # noqa: E402
from .run_memory import CATS, locomo_units  # noqa: E402
from .run_rag import load_dataset  # noqa: E402

from kg_poc.config import Config  # noqa: E402
from kg_poc.preprocess import _replace_pronouns  # noqa: E402
from kg_poc.util import Embedder  # noqa: E402

SPEC = {"hotpotqa": ("rag", 100), "2wikimultihopqa": ("rag", 100), "musique": ("rag", 50), "locomo": ("locomo", 2), "lme": ("lme", 24)}
KS = {"rag": (2, 5, 10), "locomo": (3, 5, 8, 10), "lme": (3, 5, 8, 10)}
TIME_CUE = re.compile(r"\b(when|what (?:date|day|time|year|month)|how long|how many (?:days|weeks|months|years)|before|after|since|until|"
                      r"earliest|latest|recent(?:ly)?|ago|how often|which came first|first time|last time)\b", re.I)


DEFAULT_LINK = ["alias"]          # query-linking mode used by every system comparison and the sweep (set by --link)


class Group:
    pass


# ----------------------------------------------------------------------------- loading
def make_groups(name, ext, mini, R, timer, cfg):
    kind, n = SPEC[name]
    raw = []                                            # (units, keys, disp, questions)
    if kind == "rag":
        items, passages = load_dataset(name, n, 0)
        units = [dict(id=p["id"], text=f"{p['title']}. {p['text']}") for p in passages]
        qs = [dict(q=it["question"], gold=set(it["gold_titles"]), cat="all") for it in items]
        raw.append((units, [p["title"] for p in passages], [u["text"] for u in units], qs))
    elif kind == "locomo":
        data = json.load(open(DATA / "locomo10.json", encoding="utf-8"))[:n]
        for conv in data:
            units, disp = locomo_units(conv)
            qs = [dict(q=q["question"], gold=set(q["evidence"]), cat=CATS[q["category"]]) for q in conv["qa"] if q["category"] in CATS and q["evidence"]]
            raw.append((units, [u["id"] for u in units], disp, qs))
    else:
        data = json.load(open(DATA / "longmemeval_oracle.json", encoding="utf-8"))
        rnd, by = random.Random(0), defaultdict(list)
        for x in data:
            if not x["question_id"].endswith("_abs"):
                by[x["question_type"]].append(x)
        picks = []
        for t, xs in sorted(by.items()):
            rnd.shuffle(xs)
            picks += xs[: max(1, n // len(by))]
        for x in picks:
            units, disp = [], []
            for sid, date, sess in zip(x["haystack_session_ids"], x["haystack_dates"], x["haystack_sessions"]):
                ts = datetime.strptime(date[:10], "%Y/%m/%d").strftime("%Y-%m-%dT00:00:00Z")
                for ti, t in enumerate(sess):
                    who = "User" if t["role"] == "user" else "Assistant"
                    body = t["content"].strip()
                    units.append(dict(id=f"{sid}:{ti}", text=f"{who}: {_replace_pronouns(body, who, None) if who == 'User' else body}", ts=ts,
                                      gold=bool(t.get("has_answer")), speaker=who))
                    disp.append(f"[{date}] {who}: {body}")
            gold = {u["id"] for u in units if u["gold"]}
            raw.append((units, [u["id"] for u in units], disp, [dict(q=x["question"], gold=gold, cat=x["question_type"])]))

    groups, cold0 = [], ext.cold_seconds
    t_build = time.perf_counter()
    for units, keys, disp, qs in raw:
        g = Group()
        g.units, g.keys, g.disp, g.qs = units, keys, disp, qs
        g.dense = {k: R[k].docs(disp) for k in ("minilm", "jina")}
        t = time.perf_counter()
        g.kg = KGIndex(units, ext, mini, timer=timer, cfg=Config(**cfg.__dict__), dense_vecs=g.dense["minilm"], use_index=True)
        g.build_s = time.perf_counter() - t
        g.bm = BM25(disp)
        qtxt = [q["q"] for q in qs]
        for k in ("minilm", "jina"):
            qv = R[k].queries(qtxt)
            for q, v in zip(qs, qv):
                q.setdefault("qv", {})[k] = v
        g.goldidx = [{i for i, key in enumerate(keys) if key in q["gold"]} for q in qs]
        g.bm_rank = [topk(g.bm.scores(q["q"]), 50) for q in qs]
        g.seeds, g.pprc = {}, {}
        groups.append(g)
    return kind, groups, time.perf_counter() - t_build, ext.cold_seconds - cold0


# ----------------------------------------------------------------------------- query linking
def seeds_for(g, qi, mode):
    s = g.seeds.setdefault(mode, {})
    if qi not in s:
        s[qi] = g.kg.link_query(g.qs[qi]["q"], mode)
    return s[qi]


def seed_quality(groups, mode):
    cov = hit = prec_num = prec_den = n = 0
    for g in groups:
        for qi in range(len(g.qs)):
            sd = seeds_for(g, qi, mode)
            n += 1
            gold_units = g.goldidx[qi]
            good = [ni for ni in sd if g.kg.ent_units[ni] & gold_units]
            cov += bool(sd)
            hit += bool(good)
            prec_num += len(good)
            prec_den += len(sd)
    return dict(coverage=round(cov / n, 3), hit_rate=round(hit / n, 3), seed_precision=round(prec_num / max(prec_den, 1), 3), avg_seeds=round(prec_den / n, 2))


# ----------------------------------------------------------------------------- ranking
def rank_all(g, qi, kind, mode=None, damping=0.5, pw=0.5, topd=10, gw=1.0, bw=1.0, temporal=False):
    mode = mode or DEFAULT_LINK[0]
    q = g.qs[qi]
    ds = g.dense[kind] @ q["qv"][kind]
    r_d = topk(ds, 50)
    r_b = g.bm_rank[qi]
    r_db = rrf([r_d, r_b])[:50]
    sd = seeds_for(g, qi, mode)
    if not sd:
        return dict(dense=r_d, bm25=r_b, hybrid=r_db, graph=r_d, full=r_db if bw > 0 else r_d, dg=r_d)
    ck = (qi, kind, mode, damping, pw, topd)
    r_g = g.pprc.get(ck)
    if r_g is None:
        r_g = g.pprc[ck] = topk(g.kg.ppr(sd, ds, passage_weight=pw, damping=damping, top_dense=topd) + 1e-9 * ds, 50)
    r_f = r_db if (temporal and TIME_CUE.search(q["q"])) else rrf([r_d, r_b, r_g], weights=[1.0, bw, gw])[:50]
    return dict(dense=r_d, bm25=r_b, hybrid=r_db, graph=r_g, full=r_f, dg=rrf([r_d, r_g], weights=[1.0, gw])[:50])


def metrics(groups, kind_name, ranker, sel=None):
    """ranker(g, qi) -> ranked unit indices. sel(g, qi) -> bool (dev/test split). Returns {R@k..., by_cat}."""
    ks = KS[kind_name]
    rows, cats = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for g in groups:
        for qi, q in enumerate(g.qs):
            if sel and not sel(g, qi):
                continue
            ranked = [g.keys[i] for i in ranker(g, qi)]
            for k in ks:
                v = recall_at_k(ranked, q["gold"], k)
                rows[k].append(v)
                cats[q["cat"]][k].append(v)
    out = {f"R@{k}": round(float(np.mean(v)), 4) for k, v in rows.items()}
    out["n"] = len(rows[ks[0]])
    out["score"] = round(float(np.mean([np.mean(v) for v in rows.values()])), 4)       # mean over the cutoffs
    if len(cats) > 1:
        kk = ks[len(ks) // 2]
        out["by_category"] = {c: round(float(np.mean(v[kk])), 3) for c, v in cats.items()}
    return out


def split(is_dev: bool):
    """Deterministic dev/test split of questions by a hash of the question text (stable across runs and group layouts)."""
    def f(g, qi):
        return (zlib.crc32(g.qs[qi]["q"].encode("utf-8")) % 2 == 0) == is_dev
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(SPEC))
    ap.add_argument("--model", default="knowledgator/gliner-relex-base-v1.0")
    ap.add_argument("--tag", default="")
    ap.add_argument("--link", default="alias", choices=["gliner", "alias", "alias+gliner", "union"])
    ap.add_argument("--sweep", action="store_true", help="grid-search PPR / fusion parameters on the dev half")
    a = ap.parse_args()

    DEFAULT_LINK[0] = a.link
    cfg = Config(model_name=a.model, fallback_on_isolated=False, fallback_enabled=False, chunk_words=250)
    ext = CachedExtractor(cfg.model_name)
    mini = Embedder(cfg.embed_model)
    R = {"minilm": Retriever("minilm"), "jina": Retriever("jina")}
    out = dict(model=a.model, datasets={})
    all_groups = {}
    for name in a.datasets:
        timer = Timer()
        timer.wrap(mini, "encode", "embedding_internal")
        t0 = time.perf_counter()
        kind, groups, build_s, cold_gliner = make_groups(name, ext, mini, R, timer, cfg)
        ext.save()
        all_groups[name] = (kind, groups)
        del mini.encode                                  # drop this dataset's timing wrapper (back to the class method)
        d = dict(kind=kind, groups=len(groups), questions=sum(len(g.qs) for g in groups), units=sum(len(g.units) for g in groups),
                 warm_build_seconds=round(sum(g.kg.build_seconds for g in groups), 1), cold_gliner_seconds=round(cold_gliner, 1),
                 jina_embed_seconds_total=round(R["jina"].seconds, 1),
                 entities=sum(g.kg.stats["entities"] for g in groups), rel_edges=sum(g.kg.stats["rel_edges"] for g in groups),
                 profile_warm=timer.report(), signature=[graph_signature(g.kg.pipe.g)["sha"] for g in groups][:3])
        # --- embedders and fusion with default parameters (previous configuration = minilm + gliner linking)
        res = {}
        for ek in ("minilm", "jina"):
            for sysname in ("dense", "bm25", "hybrid", "graph", "dg", "full"):
                res[f"{sysname}[{ek}]"] = metrics(groups, kind, lambda g, qi, ek=ek, s=sysname: rank_all(g, qi, ek)[s])
        # --- query-linking modes (jina)
        link = {}
        for mode in ("gliner", "alias", "alias+gliner", "union"):
            t = time.perf_counter(); cold = ext.cold_seconds
            q = seed_quality(groups, mode)
            nq = d["questions"]
            q["ms_per_query_measured"] = round(1000 * (time.perf_counter() - t) / nq, 2)     # includes cold GLiNER time on first use
            q["gliner_cold_ms_per_query"] = round(1000 * (ext.cold_seconds - cold) / nq, 1)
            q["full[jina]"] = metrics(groups, kind, lambda g, qi, m=mode: rank_all(g, qi, "jina", mode=m)["full"])
            q["graph[jina]"] = metrics(groups, kind, lambda g, qi, m=mode: rank_all(g, qi, "jina", mode=m)["graph"])
            link[mode] = q
        ext.save()
        # --- temporal fallback (jina, gliner linking)
        tf = metrics(groups, kind, lambda g, qi: rank_all(g, qi, "jina", temporal=True)["full"])
        d.update(retrieval=res, linking=link, temporal_fallback=tf,
                 time_cue_share=round(float(np.mean([bool(TIME_CUE.search(q["q"])) for g in groups for q in g.qs])), 3))
        out["datasets"][name] = d
        print(f"== {name}: {d['questions']}q {d['units']}u  warm-build {build_s:.0f}s  cold-gliner {cold_gliner:.0f}s")
        for k, v in res.items():
            print(f"   {k:16s} {v}")
        for m, v in link.items():
            print(f"   link {m:13s} cov={v['coverage']} hit={v['hit_rate']} prec={v['seed_precision']} full={v['full[jina]']['score']}")
        print(f"   temporal fallback  {tf}")
        (RESULTS / f"improved{a.tag}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")

    # ------------------------------------------------------------- tuning (dev) / reporting (test)
    if a.sweep:
        grid = list(itertools.product((0.3, 0.5, 0.7, 0.85), (0.0, 0.25, 0.5, 1.0), (5, 10, 20), (0.5, 1.0, 2.0), (0.0, 0.5, 1.0)))
        dev, test = split(True), split(False)
        t0 = time.perf_counter()
        score = {}                                              # (cfg) -> mean over datasets of dev score
        for cfgv in grid:
            dmp, pw, td, gw, bw = cfgv
            per = []
            for name, (kind, groups) in all_groups.items():
                per.append(metrics(groups, kind, lambda g, qi: rank_all(g, qi, "jina", damping=dmp, pw=pw, topd=td, gw=gw, bw=bw)["full"], dev)["score"])
            score[cfgv] = float(np.mean(per))
        best = max(score, key=score.get)
        print(f"sweep {len(grid)} configs in {time.perf_counter() - t0:.0f}s; best on dev: damping={best[0]} passage_weight={best[1]} top_dense={best[2]} graph_rrf_weight={best[3]} bm25_rrf_weight={best[4]}  (dev score {score[best]:.4f}, default {score[(0.5, 0.5, 10, 1.0, 1.0)]:.4f})")
        sweep = dict(grid_size=len(grid), best=dict(damping=best[0], passage_weight=best[1], top_dense=best[2], graph_rrf_weight=best[3], bm25_rrf_weight=best[4]),
                     dev_score_best=round(score[best], 4), dev_score_default=round(score[(0.5, 0.5, 10, 1.0, 1.0)], 4),
                     top5=[dict(cfg=list(k), dev=round(v, 4)) for k, v in sorted(score.items(), key=lambda x: -x[1])[:5]], test={})
        for name, (kind, groups) in all_groups.items():
            dflt = metrics(groups, kind, lambda g, qi: rank_all(g, qi, "jina")["full"], test)
            tuned = metrics(groups, kind, lambda g, qi: rank_all(g, qi, "jina", damping=best[0], pw=best[1], topd=best[2], gw=best[3], bw=best[4])["full"], test)
            tuned_t = metrics(groups, kind, lambda g, qi: rank_all(g, qi, "jina", damping=best[0], pw=best[1], topd=best[2], gw=best[3], bw=best[4], temporal=True)["full"], test)
            base = metrics(groups, kind, lambda g, qi: rank_all(g, qi, "jina")["hybrid"], test)
            dn = metrics(groups, kind, lambda g, qi: rank_all(g, qi, "jina")["dense"], test)
            dg = metrics(groups, kind, lambda g, qi: rank_all(g, qi, "jina")["dg"], test)
            sweep["test"][name] = dict(dense_jina=dn, dense_graph_jina=dg, dense_bm25_jina=base, ours_default=dflt, ours_tuned=tuned, ours_tuned_temporal=tuned_t)
            print(f"   TEST {name:16s} dense={dn['score']} dense+bm25={base['score']} ours_default={dflt['score']} ours_tuned={tuned['score']} +temporal={tuned_t['score']}")
        out["sweep"] = sweep
        (RESULTS / f"improved{a.tag}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("saved", RESULTS / f"improved{a.tag}.json")


if __name__ == "__main__":
    main()
