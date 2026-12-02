"""Aggregate bench/results/*.json into bench/REPORT.md (numbers only; analysis is written separately)."""
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
out = ["# Benchmark results (auto-generated)\n"]


def load(n):
    p = R / n
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


out.append("## Knowledge-base RAG (HippoRAG protocol, reduced corpus)\n")
out.append("| Dataset | Q | Passages | System | R@2 | R@5 | R@10 | ms/query |\n|---|---|---|---|---|---|---|---|")
for ds in ("hotpotqa", "2wikimultihopqa", "musique"):
    d = load(f"rag_{ds}.json")
    if not d:
        continue
    for s, r in d["retrieval"].items():
        out.append(f"| {ds} | {d['questions']} | {d['passages']} | {s} | {r['R@2']} | {r['R@5']} | {r['R@10']} | {r['ms_per_query']} |")
out.append("\n| Dataset | System | n | EM | F1 | tokens/question | prompt tok | completion tok (reasoning) |\n|---|---|---|---|---|---|---|---|")
for ds in ("hotpotqa", "2wikimultihopqa", "musique"):
    d = load(f"rag_{ds}.json")
    if d:
        for s, r in d["qa"].items():
            out.append(f"| {ds} | {s} | {r['n']} | {r['EM']} | {r['F1']} | {r['tokens_per_question']} | {r['prompt_tokens']} | {r['completion_tokens']} ({r['reasoning_tokens']}) |")
out.append("\n| Dataset | passages | ingest s | ms/passage | entities | rel edges | entity-link rate |\n|---|---|---|---|---|---|---|")
for ds in ("hotpotqa", "2wikimultihopqa", "musique"):
    d = load(f"rag_{ds}.json")
    if d:
        out.append(f"| {ds} | {d['passages']} | {d['ingest_seconds']} | {d['ingest_ms_per_passage']} | {d['graph']['entities']} | {d['graph']['rel_edges']} | {d['query_entity_link_rate']} |")

for b, title in (("locomo", "LoCoMo (long-term conversational memory)"), ("lme", "LongMemEval-oracle (subset)")):
    d = load(f"memory_{b}.json")
    if not d:
        continue
    out.append(f"\n## {title}\n")
    out.append("| System | R@3 | R@5 | R@8 | R@10 |\n|---|---|---|---|---|")
    for s, r in d["retrieval"].items():
        out.append(f"| {s} | {r['R@3']} | {r['R@5']} | {r['R@8']} | {r['R@10']} |")
    out.append("\n| System | n | score | tokens/question | prompt | completion (reasoning) | by category |\n|---|---|---|---|---|---|---|")
    for s, r in d["qa"].items():
        if "error" in r:
            out.append(f"| {s} | 0 | not run (Groq daily token cap) | | | | |")
            continue
        out.append(f"| {s} | {r['n']} | {r['score']} | {r['tokens_per_question']} | {r['prompt_tokens']} | {r['completion_tokens']} ({r['reasoning_tokens']}) | {r['by_category']} |")
    out.append(f"\nbuild total {d['build_seconds']}s ; profile: {json.dumps({k: v['seconds'] for k, v in d['profile'].items()})}")
(R.parent / "REPORT.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))


# ----------------------------------------------------------------------------- improved system (run_improved.py)
imp, big = load("improved.json"), load("improved_large.json")
if imp:
    out2 = ["\n# Improved system (Jina v5 + indexed resolver + resolver fixes + model-free query linking)\n",
            "Mean Recall over the benchmark's cutoffs (RAG: @2/5/10; memory: @3/5/8/10). Retrieval only: zero LLM tokens.\n",
            "| Benchmark | Q | dense MiniLM | dense Jina | Jina+BM25 | Jina+graph | Jina+graph+BM25 | graph alone | GLiNER-large (Jina+graph) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for n, x in imp["datasets"].items():
        r = x["retrieval"]
        lg = big["datasets"][n]["retrieval"]["dg[jina]"]["score"] if big else ""
        out2.append(f"| {n} | {x['questions']} | {r['dense[minilm]']['score']} | {r['dense[jina]']['score']} | {r['hybrid[jina]']['score']} | "
                    f"{r['dg[jina]']['score']} | {r['full[jina]']['score']} | {r['graph[jina]']['score']} | {lg} |")
    out2 += ["\n| Benchmark | linking | coverage | gold-entity hit | seed precision | seeds/q | Jina+graph+BM25 |", "|---|---|---|---|---|---|---|"]
    for n, x in imp["datasets"].items():
        for m, v in x["linking"].items():
            out2.append(f"| {n} | {m} | {v['coverage']} | {v['hit_rate']} | {v['seed_precision']} | {v['avg_seeds']} | {v['full[jina]']['score']} |")
    sw = imp.get("sweep")
    if sw:
        out2 += [f"\nTuning ({sw['grid_size']} configs, DEV half): best = {sw['best']} (dev {sw['dev_score_best']} vs default {sw['dev_score_default']}).\n",
                 "| Benchmark (TEST half) | dense Jina | dense+graph | default fusion | tuned fusion | tuned + temporal fallback |", "|---|---|---|---|---|---|"]
        for n, v in sw["test"].items():
            out2.append(f"| {n} | {v['dense_jina']['score']} | {v['dense_graph_jina']['score']} | {v['ours_default']['score']} | {v['ours_tuned']['score']} | {v['ours_tuned_temporal']['score']} |")
    out2 += ["\n| Benchmark | units | cold GLiNER s (base) | graph build s (cached extraction) | entities | GLiNER-large cold s | large entities |", "|---|---|---|---|---|---|---|"]
    for n, x in imp["datasets"].items():
        out2.append(f"| {n} | {x['units']} | {x['cold_gliner_seconds'] or 'cached'} | {x['warm_build_seconds']} | {x['entities']} | "
                    f"{big['datasets'][n]['cold_gliner_seconds'] if big else ''} | {big['datasets'][n]['entities'] if big else ''} |")
    eq, mg = load("equivalence_test.json"), load("micro_gliner.json")
    if eq:
        out2.append(f"\nIndexed resolver equivalence test (300 passages): identical graph = {eq['identical_graph']}; entity-resolution {eq['legacy_scan']['entity_resolution_s']}s -> "
                    f"{eq['indexed']['entity_resolution_s']}s ({eq['resolution_speedup']}x).")
    if mg:
        out2.append("\nGLiNER micro-benchmark (96 passages, RTX 3050 4GB): " + "; ".join(f"{k}: {v['ms_per_passage']} ms/passage" for k, v in mg["results"].items() if isinstance(v, dict)))
    (R.parent / "REPORT.md").write_text((R.parent / "REPORT.md").read_text(encoding="utf-8") + "\n".join(out2) + "\n", encoding="utf-8")
    print("\n".join(out2))
