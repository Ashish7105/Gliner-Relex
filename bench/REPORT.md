# Benchmark results (auto-generated)

## Knowledge-base RAG (HippoRAG protocol, reduced corpus)

| Dataset | Q | Passages | System | R@2 | R@5 | R@10 | ms/query |
|---|---|---|---|---|---|---|---|
| hotpotqa | 100 | 999 | dense | 0.605 | 0.815 | 0.91 | 0.2 |
| hotpotqa | 100 | 999 | bm25 | 0.58 | 0.725 | 0.94 | 11.2 |
| hotpotqa | 100 | 999 | dense+bm25 | 0.595 | 0.84 | 0.95 | 0.2 |
| hotpotqa | 100 | 999 | ours_graph | 0.585 | 0.82 | 0.92 | 549.6 |
| hotpotqa | 100 | 999 | ours_hybrid | 0.61 | 0.84 | 0.915 | 549.8 |
| hotpotqa | 100 | 999 | ours_full | 0.625 | 0.835 | 0.93 | 549.6 |
| 2wikimultihopqa | 100 | 786 | dense | 0.54 | 0.7025 | 0.7925 | 0.4 |
| 2wikimultihopqa | 100 | 786 | bm25 | 0.5675 | 0.7275 | 0.7725 | 12.0 |
| 2wikimultihopqa | 100 | 786 | dense+bm25 | 0.615 | 0.7225 | 0.775 | 0.4 |
| 2wikimultihopqa | 100 | 786 | ours_graph | 0.6525 | 0.7325 | 0.8025 | 1097.3 |
| 2wikimultihopqa | 100 | 786 | ours_hybrid | 0.5625 | 0.72 | 0.7925 | 1097.7 |
| 2wikimultihopqa | 100 | 786 | ours_full | 0.63 | 0.74 | 0.8075 | 1097.3 |
| musique | 50 | 954 | dense | 0.4483 | 0.57 | 0.6433 | 0.2 |
| musique | 50 | 954 | bm25 | 0.42 | 0.4867 | 0.5483 | 10.4 |
| musique | 50 | 954 | dense+bm25 | 0.4217 | 0.5567 | 0.6117 | 0.2 |
| musique | 50 | 954 | ours_graph | 0.3967 | 0.5383 | 0.62 | 428.7 |
| musique | 50 | 954 | ours_hybrid | 0.4333 | 0.5667 | 0.6333 | 428.9 |
| musique | 50 | 954 | ours_full | 0.425 | 0.57 | 0.6417 | 428.7 |

| Dataset | System | n | EM | F1 | tokens/question | prompt tok | completion tok (reasoning) |
|---|---|---|---|---|---|---|---|
| hotpotqa | dense+bm25 | 20 | 0.5 | 0.567 | 666.4 | 12468 | 859 (634) |
| hotpotqa | ours_full | 20 | 0.4 | 0.5 | 677.0 | 12531 | 1010 (784) |
| hotpotqa | oracle | 20 | 0.5 | 0.636 | 368.2 | 6623 | 742 (505) |
| 2wikimultihopqa | dense+bm25 | 20 | 0.6 | 0.633 | 549.6 | 10077 | 915 (675) |
| 2wikimultihopqa | ours_full | 20 | 0.6 | 0.6 | 565.0 | 10294 | 1006 (767) |
| 2wikimultihopqa | oracle | 20 | 0.85 | 0.883 | 380.1 | 6668 | 935 (675) |
| musique | dense+bm25 | 20 | 0.3 | 0.342 | 667.5 | 11908 | 1442 (1212) |
| musique | ours_full | 20 | 0.25 | 0.292 | 649.4 | 11678 | 1309 (1079) |
| musique | oracle | 20 | 0.65 | 0.675 | 482.9 | 8312 | 1346 (1097) |

| Dataset | passages | ingest s | ms/passage | entities | rel edges | entity-link rate |
|---|---|---|---|---|---|---|
| hotpotqa | 999 | 1722.1 | 1723.8 | 5052 | 4516 | 0.98 |
| 2wikimultihopqa | 786 | 1031.3 | 1312.1 | 3418 | 3016 | 0.99 |
| musique | 954 | 595.2 | 623.9 | 4647 | 4057 | 0.98 |

## LoCoMo (long-term conversational memory)

| System | R@3 | R@5 | R@8 | R@10 |
|---|---|---|---|---|
| dense | 0.3081 | 0.4026 | 0.4688 | 0.5017 |
| bm25 | 0.4128 | 0.4652 | 0.5236 | 0.551 |
| dense+bm25 | 0.3944 | 0.4832 | 0.5431 | 0.5728 |
| ours_graph | 0.3403 | 0.4097 | 0.4779 | 0.5017 |
| ours_full | 0.4109 | 0.4738 | 0.5395 | 0.5674 |

| System | n | score | tokens/question | prompt | completion (reasoning) | by category |
|---|---|---|---|---|---|---|
| dense+bm25 | 58 | 0.301 | 604.3 | 32161 | 2889 (2176) | {'multi-hop': 0.106, 'temporal': 0.644, 'open-domain': 0.1, 'single-hop': 0.326} |
| ours_full | 58 | 0.335 | 599.0 | 31653 | 3091 (2328) | {'multi-hop': 0.158, 'temporal': 0.63, 'open-domain': 0.097, 'single-hop': 0.423} |

build total 306.3s ; profile: {"entity_resolution": 171.95, "gliner_inference": 109.7, "embedding": 19.58, "query_entity_linking": 18.99, "ppr": 0.56, "label_retrieval": 0.35}

## LongMemEval-oracle (subset)

| System | R@3 | R@5 | R@8 | R@10 |
|---|---|---|---|---|
| dense | 0.5639 | 0.6194 | 0.8153 | 0.9 |
| bm25 | 0.5292 | 0.6542 | 0.7514 | 0.8069 |
| dense+bm25 | 0.5708 | 0.7236 | 0.7861 | 0.8778 |
| ours_graph | 0.5278 | 0.7028 | 0.7861 | 0.8625 |
| ours_full | 0.5847 | 0.6194 | 0.8569 | 0.8986 |

| System | n | score | tokens/question | prompt | completion (reasoning) | by category |
|---|---|---|---|---|---|---|
| dense+bm25 | 24 | 0.542 | 1180.7 | 26195 | 2141 (1486) | {'knowledge-update': 0.5, 'multi-session': 0.75, 'single-session-assistant': 0.75, 'single-session-preference': 0.0, 'single-session-user': 1.0, 'temporal-reasoning': 0.25} |
| ours_full | 0 | not run (Groq daily token cap) | | | | |

build total 176.9s ; profile: {"gliner_inference": 142.88, "embedding": 26.84, "query_entity_linking": 3.71, "entity_resolution": 2.58, "label_retrieval": 0.67, "ppr": 0.08}

# Improved system (Jina v5 + indexed resolver + resolver fixes + model-free query linking)

Mean Recall over the benchmark's cutoffs (RAG: @2/5/10; memory: @3/5/8/10). Retrieval only: zero LLM tokens.

| Benchmark | Q | dense MiniLM | dense Jina | Jina+BM25 | Jina+graph | Jina+graph+BM25 | graph alone | GLiNER-large (Jina+graph) |
|---|---|---|---|---|---|---|---|---|
| hotpotqa | 100 | 0.7767 | 0.8867 | 0.8517 | 0.8867 | 0.865 | 0.8383 | 0.88 |
| 2wikimultihopqa | 100 | 0.6783 | 0.7675 | 0.7325 | 0.7708 | 0.7583 | 0.765 | 0.7717 |
| musique | 50 | 0.5539 | 0.6622 | 0.5744 | 0.6639 | 0.6011 | 0.6189 | 0.6583 |
| locomo | 231 | 0.4203 | 0.6186 | 0.5856 | 0.6185 | 0.6258 | 0.613 | 0.6194 |
| lme | 24 | 0.7247 | 0.8233 | 0.7764 | 0.8264 | 0.8135 | 0.7774 | 0.8128 |

| Benchmark | linking | coverage | gold-entity hit | seed precision | seeds/q | Jina+graph+BM25 |
|---|---|---|---|---|---|---|
| hotpotqa | gliner | 0.98 | 0.9 | 0.332 | 5.6 | 0.8617 |
| hotpotqa | alias | 1.0 | 0.92 | 0.301 | 6.74 | 0.865 |
| hotpotqa | alias+gliner | 1.0 | 0.92 | 0.301 | 6.74 | 0.865 |
| hotpotqa | union | 1.0 | 0.93 | 0.278 | 7.69 | 0.865 |
| 2wikimultihopqa | gliner | 0.99 | 0.95 | 0.469 | 3.71 | 0.7575 |
| 2wikimultihopqa | alias | 1.0 | 0.97 | 0.433 | 4.32 | 0.7583 |
| 2wikimultihopqa | alias+gliner | 1.0 | 0.97 | 0.433 | 4.32 | 0.7583 |
| 2wikimultihopqa | union | 1.0 | 0.97 | 0.412 | 4.71 | 0.7583 |
| musique | gliner | 0.98 | 0.68 | 0.254 | 3.78 | 0.5994 |
| musique | alias | 1.0 | 0.76 | 0.284 | 3.66 | 0.6011 |
| musique | alias+gliner | 1.0 | 0.76 | 0.284 | 3.66 | 0.6011 |
| musique | union | 1.0 | 0.78 | 0.252 | 4.36 | 0.6017 |
| locomo | gliner | 0.996 | 0.948 | 0.375 | 3.9 | 0.6284 |
| locomo | alias | 0.996 | 0.922 | 0.374 | 3.82 | 0.6258 |
| locomo | alias+gliner | 0.996 | 0.922 | 0.374 | 3.82 | 0.6258 |
| locomo | union | 0.996 | 0.948 | 0.363 | 4.15 | 0.6256 |
| lme | gliner | 0.917 | 0.792 | 0.472 | 2.21 | 0.8104 |
| lme | alias | 0.958 | 0.833 | 0.519 | 2.25 | 0.8135 |
| lme | alias+gliner | 0.958 | 0.833 | 0.519 | 2.25 | 0.8135 |
| lme | union | 0.958 | 0.833 | 0.439 | 2.75 | 0.8104 |

Tuning (432 configs, DEV half): best = {'damping': 0.5, 'passage_weight': 0.5, 'top_dense': 5, 'graph_rrf_weight': 0.5, 'bm25_rrf_weight': 0.0} (dev 0.7615 vs default 0.7319).

| Benchmark (TEST half) | dense Jina | dense+graph | default fusion | tuned fusion | tuned + temporal fallback |
|---|---|---|---|---|---|
| hotpotqa | 0.9 | 0.9056 | 0.8861 | 0.9 | 0.8972 |
| 2wikimultihopqa | 0.7383 | 0.7417 | 0.7383 | 0.7533 | 0.75 |
| musique | 0.7063 | 0.7123 | 0.63 | 0.6954 | 0.6448 |
| locomo | 0.5865 | 0.5886 | 0.5879 | 0.5961 | 0.6003 |
| lme | 0.8083 | 0.8333 | 0.8096 | 0.8179 | 0.7699 |

| Benchmark | units | cold GLiNER s (base) | graph build s (cached extraction) | entities | GLiNER-large cold s | large entities |
|---|---|---|---|---|---|---|
| hotpotqa | 999 | cached | 29.7 | 5021 | 410.2 | 4264 |
| 2wikimultihopqa | 786 | cached | 21.5 | 3389 | 138.6 | 2749 |
| musique | 954 | cached | 23.8 | 4618 | 175.0 | 4150 |
| locomo | 788 | cached | 8.2 | 657 | 99.6 | 295 |
| lme | 476 | cached | 7.5 | 1404 | 196.4 | 1059 |

Indexed resolver equivalence test (300 passages): identical graph = True; entity-resolution 9.99s -> 1.6s (6.24x).

GLiNER micro-benchmark (96 passages, RTX 3050 4GB): fp32 per-call: 63.8 ms/passage; fp32 batch=4: 81.2 ms/passage; fp32 batch=8: 383.8 ms/passage; fp32 batch=16: 803.8 ms/passage; fp16 batch=1: 91.9 ms/passage; fp16 batch=8: 175.0 ms/passage; fp16 batch=16: 404.3 ms/passage
