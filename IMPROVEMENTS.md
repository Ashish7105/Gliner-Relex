# GLiNER-Relex Knowledge-Graph POC: improvement log

A running record of every architecture, quality and speed change, from the first build to now, plus the roadmap.
**How to use it:** add a new entry at the top of [Change log](#3-change-log) whenever something changes, update the
[metrics ledger](#2-metrics-ledger), and move items between *Planned* / *Done* / *Refuted* in the [roadmap](#5-roadmap).
Numbers always name the benchmark, the sample and the hardware. If a number is an estimate, it says so.

- Hardware used for all numbers: Windows 11 laptop, 15 GB RAM (about 3 GB free while benchmarking), NVIDIA RTX 3050 Laptop 4 GB.
- Raw results: `bench/results/*.json`. Generated tables: `bench/REPORT.md`. Method details: `bench/` scripts (see [section 7](#7-how-to-reproduce)).
- Last updated: 2026-12-02.
- Study guide with diagrams: `GLiNER-Relex_Study_Cookbook.docx` (this file is the running log; the cookbook is the explanation).

---

## 1. Where we are now (one-screen summary)

| Area | Original POC | Now |
|---|---|---|
| Retrieval embedder | MiniLM-L6 (384-d) | **Jina v5 text-small** (1024-d, bf16, 1.4 GB VRAM) as a separate *retrieval* embedder; MiniLM stays for cheap internal label/entity matching |
| Retrieval fusion | dense + BM25 + graph (RRF) | **dense + graph** (BM25 dropped, since it hurts once the dense model is strong) |
| Query entity linking | GLiNER call per question (135 ms GPU, 550-1,100 ms CPU) | **Alias-dictionary lookup** (about 0.05 ms, no model) |
| Entity resolution | Full scans of the graph per mention (quadratic) | **Indexed lookups**, identical graph, about 17-20x faster |
| Conversation data | One new entity per mention of a first name (421 "Caroline" nodes) | **One node per speaker**; speakers passed as the chat sender |
| Hardware | CPU only (CPU-only PyTorch installed) | **GPU** (CUDA PyTorch, auto-detected; `KG_DEVICE=cpu` to override) |
| HotpotQA ingest (999 passages) | 1,722 s | **about 90 s** (60 s GLiNER + 30 s graph build; passage embedding is extra, see ledger) |
| LoCoMo ingest (788 turns, 2 conversations) | 306 s | **about 52 s** (43.5 s GLiNER + 8.2 s graph build) |
| Mean recall (5 benchmarks) | 0.50-0.80 | **0.62-0.89** (see ledger) |

Honest headline: **most of the quality gain comes from the Jina v5 embedder. The knowledge graph adds a small extra
(+0.2 to +2.5 recall points on the held-out test halves, positive on 5 of 5 but within noise on each).** The graph's
clearest wins are structural (it now builds a correct graph on dialogue data) and speed.

---

## 2. Metrics ledger

All retrieval numbers are *mean Recall over the benchmark's cutoffs* (RAG: @2/5/10; memory: @3/5/8/10) and cost **zero LLM tokens**.
RAG sets use the HippoRAG protocol on a *reduced corpus* (the union of the sampled questions' passages), so absolute values are higher than
published ones. LoCoMo = 2 of 10 conversations, categories 1-4 (231 questions after dropping questions with no evidence turn).
LongMemEval = 24 questions, `oracle` variant, abstention questions skipped.

### 2.1 Retrieval quality

| Benchmark (questions) | Original system (MiniLM + graph + BM25) | Jina dense only | **Jina dense + graph** | Notes |
|---|---|---|---|---|
| HotpotQA (100) | 0.797 | 0.887 | **0.887** | |
| 2WikiMultiHopQA (100) | 0.726 | 0.768 | **0.771** | |
| MuSiQue (50) | 0.546 | 0.662 | **0.664** | graph alone is below dense here (0.619) |
| LoCoMo (231) | 0.498 | 0.619 | **0.619** | graph-only is best on the temporal category (0.937 vs 0.841 dense, Recall@8) |
| LongMemEval-oracle (24) | 0.740 | 0.823 | **0.826** | |

Held-out test half (questions split by hash of the question text; fusion parameters tuned on the other half), mean recall:

| Benchmark | dense Jina | dense + graph | tuned fusion |
|---|---|---|---|
| HotpotQA | 0.900 | 0.906 | 0.900 |
| 2Wiki | 0.738 | 0.742 | 0.753 |
| MuSiQue | 0.706 | 0.712 | 0.695 |
| LoCoMo | 0.587 | 0.589 | 0.596 |
| LongMemEval | 0.808 | 0.833 | 0.818 |

Reading: adding the graph to Jina dense is positive on all five test halves (+0.002 to +0.025) but each half has only 12-125 questions,
so none of these gaps is statistically solid on its own. Tuned fusion is not clearly better than plain dense + graph.

### 2.2 Answer quality (LLM, Groq `openai/gpt-oss-120b`, reasoning low): **baseline system only**

| Benchmark | n | dense+BM25 | ours (MiniLM, graph+BM25) | gold passages ("oracle") | tokens/question |
|---|---|---|---|---|---|
| HotpotQA (F1) | 20 | 0.567 | 0.500 | 0.636 | about 670 |
| 2Wiki (F1) | 20 | 0.633 | 0.600 | 0.883 | about 550-565 |
| MuSiQue (F1) | 20 | 0.342 | 0.292 | 0.675 | about 650-670 |
| LoCoMo (F1, 58 q) | 58 | 0.301 | 0.335 | n/a | about 600 |
| LongMemEval (judge, 24 q) | 24 | 0.542 | **not run** (Groq daily token cap hit) | n/a | about 1,180 |

**Not yet re-measured for the improved system** (Jina dense + graph). The oracle ceiling (0.64 / 0.88 / 0.68) shows retrieval still limits
answers. The graph adds **zero** LLM tokens at query time. Samples are 20-58 questions, so gaps of 0.03-0.07 are noise.

### 2.3 Speed

| Measurement | CPU, original | GPU | + indexed resolver and fixes | Where |
|---|---|---|---|---|
| HotpotQA ingest, 999 passages | 1,722 s | 532 s (3.2x) | **about 90 s** (60 s GLiNER + 30 s build) | `rag_hotpotqa_cpu.json`, `rag_hotpotqa_gpu.json`, `improved.json` |
| 2Wiki ingest, 786 passages | 1,031 s | n/a | about 74 s (52 + 21.5) | |
| MuSiQue ingest, 954 passages | 595 s | n/a | about 88 s (64.5 + 23.8) | |
| LoCoMo ingest, 788 turns | n/a | 306 s | about 52 s (43.5 + 8.2) | `memory_locomo.json`, `improved.json` |
| GLiNER inference, HotpotQA | 1,270 s | 187 s (6.8x) | about 60 s (the second figure comes from a different run; see note) | |
| Internal embedding, HotpotQA | 122 s | 34 s (3.6x) | about 13 s | |
| Entity resolution, HotpotQA | 344 s (7,461 calls) | 290 s | **about 14 s** | |
| Query latency, graph path (HotpotQA) | 550 ms | 135 ms (4.1x) | **about 0.05 ms** with alias linking | |
| Query entity linking, 100 queries | 54 s | 13 s | about 0.005 s | |

Notes:
- The "about 60 s GLiNER" cold figure is from the run where the extraction cache was filled; per-call GPU cost on identical inputs is about
  65 ms per passage (`micro_gliner.json`). The 187 s GPU figure above was measured inside the full pipeline, which sends longer label sets per call.
  Treat the two as the same order of magnitude, not a like-for-like speedup.
- Jina passage embedding is not in the "about 90 s": it is a one-off cost of roughly 55 ms per 180-word passage (measured on a 64-passage test, so about 1 minute per
  1,000 passages; an estimate).
- Total ingest including GLiNER is *cold* time. Graph-build seconds (30 / 21.5 / 23.8 / 8.2) are with the extraction cache warm.

---

## 3. Change log

Newest first. Each entry: what changed, why, evidence, files.

### 2026-12-02: repository published (no pipeline change)
- **What changed:** added `.gitignore` (excludes `.env`, `.venv`, `bench/data/*.json`, caches), `.env.example` (every variable the code reads, all optional), `bench/download_data.py` (re-downloads the five benchmark datasets, about 70 MB), and extended `requirements.txt` (`peft`, CUDA torch note). README gained Setup, a "Research, problems and how they were solved" section and a trust-the-numbers section.
- **Not in the repo:** secrets, the virtualenv, datasets, `extract_cache_*.pkl`, `emb_cache/` (all regenerated). Raw result JSONs, logs, `REPORT.md`, the cookbook (.docx/.pdf) are included.
- **Secrets check:** `.env` (holds a Groq key) is git-ignored; the tree was scanned for key patterns before the first commit.

### 2026-11-19: documentation (no code change)
- **What changed:** wrote `GLiNER-Relex_Study_Cookbook.docx` (fundamentals, diagrams, full pipeline with the file behind each step, benchmarks, every improvement with before/now numbers, honest-claims chapter, Q&A, recipes, file reference) and rewrote `README.md` (pipeline diagram, file map, benchmark and speed tables, improvement summary).
- **Regression check:** `tests/test_units.py` and `tests/test_error_injection.py` re-run: both PASS (detector coverage 7/7, 0 clean facts broken, undo OK).
- **Corrections found while documenting:** (1) alias linking matched or beat GLiNER on 4 of 5 benchmarks, not all five (LoCoMo hit rate 0.92 vs 0.95); (2) `make_reasoner()` prefers Groq (`GROQ_API_KEY`) over Anthropic, README previously said Anthropic only; (3) the "GLiNER about 94% of ingest" figure comes from the first profile, in the full HotpotQA CPU run GLiNER was 1,270 of 1,722 s (74%) and entity resolution 344 s (20%).

### 2026-11-18 (c): Resolver bug fixes, speaker-aware ingest, alias query linking
- **Bug:** a bare first name ("Caroline") scored 0.6 on name compatibility, so 0.55 x 0.6 + 0.3 = 0.63 < 0.65 link threshold, so a new entity per mention. Once two same-name
  candidates existed the "unique" bonus disappeared and no later mention could ever link. LoCoMo conversation 0 had **421 "Caroline" and 372 "Melanie" entities**
  (1,218 entities for 365 distinct names); conversation 1 had 498 "Jon" and 378 "Gina". Query seeds averaged **386 per question at 0.6% precision**.
- **Fix 1:** a mention that exactly equals an entity's whole name scores 1.0 (same as an exact two-word match). `kg_poc/resolver.py::name_compat`.
- **Fix 2:** dialogue turns are ingested as `chat` documents with the speaker as sender, so the speaker is resolved first and gets the "same thread" signal.
  `bench/kg_index.py` (`use_speakers`), `bench/run_memory.py`, `bench/run_improved.py`.
- **Result:** LoCoMo entities 2,160 -> 657; one "Caroline", "Melanie", "Jon", "Gina" node; seed precision 1.2% -> 37%; seeds/question 155 -> 3.9; graph build 59 s -> 8 s.
- **No regression:** `run_demo.py` output (offline) is byte-identical before and after; `tests/test_units.py` and `tests/test_error_injection.py` pass.
- **Alias query linking:** longest-first n-gram match of the question against the graph's alias dictionary (`KGIndex.link_alias`, stop-word list). Gold-entity hit rate matched or beat GLiNER
  linking on 4 of 5 benchmarks (e.g. MuSiQue 0.76 vs 0.68, LongMemEval 0.83 vs 0.79; LoCoMo is slightly lower, 0.92 vs 0.95, and its final fused recall is 0.626 vs 0.628)
  at about 0.05 ms instead of 135 ms (GPU). Modes available: `gliner | alias | alias+gliner | union`.
- Known remaining weakness: query-link precision is still only 25-52% (a seed counts as precise if its entity occurs in a gold passage; many valid-but-unrelated seeds are counted wrong).

### 2026-11-18 (b): Jina v5 retrieval embedder, indexed resolver, extraction cache
- **Jina v5 text-small** (`jinaai/jina-embeddings-v5-text-small`): task `retrieval`, `query`/`document` prompts, bf16, max length 512. Needs `peft` and `trust_remote_code=True`
  (runs code from the model repo; pin a revision before any production use). **Licence CC-BY-NC-4.0 = non-commercial only.** Kept *separate* from the internal MiniLM so entity/label matching stays cheap.
  Dense mean recall MiniLM -> Jina: HotpotQA 0.777 -> 0.887, 2Wiki 0.678 -> 0.768, MuSiQue 0.554 -> 0.662, LoCoMo 0.420 -> 0.619, LongMemEval 0.725 -> 0.823. `bench/accel.py::Retriever`.
- **Indexed graph lookups** (`kg_poc/graph.py`, switch `use_index`): `rels_of`, `doc_entities`, `mentions_of` used to scan every relation or mention on each call (called per candidate, per mention = quadratic).
  Now lazily-built indexes, updated incrementally on `add_rel` / `resolve_mention` / `create_entity` / `rename`, and invalidated in the healer's merge / split / retype / undo.
- **Fuzzy-name pool** (`Graph.fuzzy_pool`, `resolver._sim_at_least`): fuzzy spelling matches (`SequenceMatcher >= 0.85`) now only consider entities in a feasible length bucket and pass the two cheap upper bounds
  (`real_quick_ratio`, `quick_ratio`) before the exact check. Same truth value as before, by construction.
- **Proof of equivalence:** `python -m bench.test_equiv`: 300 HotpotQA passages ingested with the original scans vs the indexes on identical cached extractions: identical graph content hash
  (1,694 entities / 2,700 aliases / 1,386 relations / 2,227 mentions); resolution 9.99 s -> 1.6 s (6.2x on this small graph; 290 s -> 14 s at 999 passages).
- **Extraction cache** (`bench/accel.py::CachedExtractor`): GLiNER outputs and embeddings cached on disk (model loaded lazily on a miss), so every later experiment (PPR sweeps, linking modes, resolver
  changes) re-ingests in seconds to minutes and can be diffed against earlier graphs (`graph_signature`).
- **Experiment harness:** `bench/run_improved.py` evaluates all systems, linking modes, temporal fallback and a PPR/fusion grid (dev/test split) across all five benchmarks.

### 2026-11-18 (a): GPU
- Installed CUDA PyTorch (`torch 2.14.1+cu126`) into `.venv`; `GlinerExtractor` and `Embedder` auto-select `cuda` (override: `KG_DEVICE=cpu`). VRAM use: GLiNER base about 1.3 GB peak, Jina about 1.9 GB peak. Both fit in 4 GB.
- HotpotQA retrieval numbers identical to the CPU run to four decimals (graph differs by one entity). Speedups in [2.3](#23-speed).

### Earlier (benchmark build-out)
- Selected open benchmarks and wrote the harness (`bench/common.py`, `kg_index.py`, `run_rag.py`, `run_memory.py`, `report.py`): HotpotQA / 2Wiki / MuSiQue (HippoRAG protocol), LoCoMo, LongMemEval-oracle.
  Retrieval metrics cost zero tokens; QA runs on small samples with a token-accounted, cached, rate-limit-aware Groq client.
- **Profile finding:** GLiNER inference was about 94% of ingest time on CPU (about 0.5 s per call). The LLM-fallback "isolated entities" trigger fired on **67 of 71 chunks** and ran a second GLiNER pass.
  Added `Config.fallback_enabled` / `fallback_on_isolated` switches; bulk indexing runs with them off -> about **2x faster ingest with identical retrieval results**.
  (Default `Config` keeps the fallback **on** for the product path; the benchmarks run with it **off**.)
- **Baseline findings:** our graph was about even with dense + BM25 on retrieval (HotpotQA R@5 0.835 vs 0.840; LoCoMo R@8 0.540 vs 0.543) with a small edge on multi-hop / multi-session questions
  (LongMemEval multi-session R@8 0.85 vs 0.675; LoCoMo multi-hop 0.235 vs 0.197) and a weakness on temporal questions with BM25 fused in.

### Earlier (the POC itself)
- Built the full pipeline from the guide: clean -> chunk -> label store retrieval (hybrid embedding + keyword) -> GLiNER-Relex -> score check (12.5) -> LLM fallback with one rerun ->
  verification band -> entity resolution (aliases, fuzzy, context signals, decision bands) -> bitemporal fact writes (valid_from/till, functional relations, out-of-order guard, quarantine) ->
  self-healing graph (detectors, issue queue, rules, verifier, reversible ChangeSets, learner, kill switch) -> metrics -> Memgraph/Cypher export and an HTML graph view.
- LLM layer: Groq (default `openai/gpt-oss-120b`), Anthropic, or an offline rule-based reasoner; the pipeline runs fully offline.
- Tests: `tests/test_units.py`, `tests/test_error_injection.py` (both pass; the second checks the healer fixes injected errors without breaking clean facts, and that undo works).

---

## 4. Experiments that did NOT help (kept so nobody repeats them)

| Idea | Result | Evidence |
|---|---|---|
| Keep BM25 in the fusion once the dense model is Jina | **Hurts**: dense + BM25 below dense alone on 5 of 5 benchmarks (e.g. MuSiQue 0.574 vs 0.662) | `improved.json` |
| Temporal-question fallback to dense + BM25 (questions with a time cue) | **No gain** with Jina; slightly hurts LongMemEval (0.793 vs 0.814) | `improved.json` |
| GLiNER batched inference on the 4 GB GPU | **6-12x slower** per passage at batch 8-16 (out-of-memory warnings; the relation head's memory grows with batch size). Outputs unchanged. | `micro_gliner.json` |
| GLiNER fp16 | **No reliable speedup** (53 vs 66 ms in one pass, 6.25 vs 6.02 s in the repeat); changes about 0.1-0.2% of outputs. A call is bound by CPU/Python overhead, not GPU compute. | `micro_gliner.json`, clean re-run |
| `gliner-relex-large-v1.0` (467M) at the same thresholds | **Fewer entities and relations** (e.g. HotpotQA 4,264 vs 5,021 entities; LoCoMo 295 vs 657), no retrieval gain (dense+graph 0.880 vs 0.887; LongMemEval 0.813 vs 0.826), **about 7x slower** (HotpotQA 410 s vs 60 s cold). Thresholds were not re-tuned for it, so this is "at default thresholds", not a full verdict. | `improved_large.json` |
| Graph alone as the retriever | Below dense on most benchmarks; useful only as a fused signal | `improved.json` |

---

## 5. Roadmap

Status: **Planned** / **In progress** / **Done** (move done items into the change log with evidence). Priority: P1 = biggest expected value.

### 5.1 Measurement (do first: the numbers we trust least)
| P | Item | Why |
|---|---|---|
| P1 | **Answer-quality run for the improved system** (Jina dense + graph vs Jina dense) on all five benchmarks, incl. the missing LongMemEval judge score | Only retrieval is re-measured; Groq's free daily cap (200k tokens) blocked it. Cached answers make a re-run cheap once the cap resets: `python -m bench.run_memory --bench lme --n 24`. |
| P1 | Larger samples + confidence intervals (bootstrap) | Test halves are 12-125 questions; today's +0.2 to +2.5 gains cannot be separated from noise. Run all 10 LoCoMo conversations, 500+ LongMemEval questions, add MultiHop-RAG (downloaded, not run), add distractor passages (`--distractors`) for a harder corpus. |
| P2 | Add a **regression test for the name cascade** to `tests/` | The "Caroline x421" bug was invisible to the existing tests (the sample email data does not repeat bare first names). |
| P2 | Per-question-type and per-hop analysis | MuSiQue and LoCoMo multi-hop are where the graph should matter most and currently do not help. |

### 5.2 Retrieval quality
| P | Item | Idea |
|---|---|---|
| P1 | **Query-time relation matching / fact retrieval** | Today the graph is only entity co-occurrence + relation edges for PageRank. Match the question's relation phrase against stored facts and return supporting passages directly; likely the real multi-hop win. |
| P1 | **Use bitemporal facts for temporal and knowledge-update questions** | LoCoMo temporal and LongMemEval knowledge-update / temporal-reasoning are where the design promises an edge (valid_from / valid_till, "current" facts); the benchmarks currently only retrieve passages. |
| P2 | Seed quality: type-aware seeds, drop hub entities (speakers), weight by entity salience, expand multi-hop (2-step) | Seed precision is still 25-52%; MuSiQue hit rate is only 0.76. |
| P2 | Learn fusion weights per question type (a small classifier or per-type grid) | One global fusion setting is a compromise; the graph helps some question types and hurts others. |
| P3 | Try `jina-embeddings-v5-text-nano` (239M) for a speed/quality trade-off; Matryoshka truncation | Measure the quality loss vs 2.5x fewer parameters. |
| P3 | Embed *facts* (triples) as well as passages | Gives the dense side a structured view. |

### 5.3 Speed
| P | Item | Idea |
|---|---|---|
| P1 | **Remove the remaining per-chunk overhead** (now about 30 s of graph build per 1,000 passages, of which about 13 s is internal single-text embeddings at about 26 ms each, about 14 s resolution) | Reuse the retrieval embedder's vectors for chunk context; batch or cache label/entity embeddings; profile the rest of the pipeline (temporal writes, label lifecycle). |
| P2 | GLiNER is overhead-bound (about 65 ms per call regardless of fp16): try **ONNX / TensorRT export**, tokenizer caching, a worker pool for CPU-side pre/post-processing, or a bigger GPU where batching fits | Batching was 6-12x slower on 4 GB; on 12 GB+ it may help. |
| P2 | Persist the graph and indexes (save/load) so retrieval does not need a re-ingest | Today every benchmark re-builds from the cached extractions. |
| P3 | Incremental-ingest benchmark (add one document to an existing 10k-passage graph) | The real production latency; not measured. |

### 5.4 Resolver and graph quality
| P | Item | Idea |
|---|---|---|
| P1 | **Ambiguous with identical names should link, not create** | When all top candidates have the same normalised name and type and nothing distinguishes them, link to the best and queue a merge, instead of creating yet another entity. The exact-match fix covers the common case, not this one. |
| P2 | Re-balance context penalties for dialogue | "Different organization" (-0.15) fired because of a spurious "works at" fact. Gate the penalty on fact confidence / entity type, or make it source-aware. |
| P2 | Measure entity-resolution quality with gold labels (pairwise precision / recall) | We only measure it indirectly through retrieval and duplicate-name counts. |
| P3 | Re-tune GLiNER-large thresholds, then re-test it | The large model looked worse only at the thresholds tuned for base. |

### 5.5 Cost and product
| P | Item | Idea |
|---|---|---|
| P2 | Cut QA tokens (550-1,180 per question): fewer or compressed passages, a smaller reader | The graph adds no tokens; the reader prompt is the whole cost. |
| P2 | Test `memgraph_load.py` against a live Memgraph | Written but never run against a real instance. |
| P2 | Licence check for production | Jina v5 is non-commercial (CC-BY-NC-4.0); GLiNER-Relex models are Apache-2.0. Plan an alternative (a commercial-licence embedder) if this ships commercially. |
| P3 | Pin the Jina model revision (the loader runs remote code) | Supply-chain hygiene. |

---

## 6. Known limitations and caveats

- **Reduced corpora:** the RAG benchmarks index only the sampled questions' passages, so absolute recall is higher than published numbers. Comparisons between our systems are valid; comparisons to papers are not.
- **Published SOTA figures are mostly vendor self-reports** with different protocols, readers and judges (e.g. Mem0's 92.5 on LoCoMo); do not compare directly to our numbers.
- **Small samples:** per-benchmark test halves of 12-125 questions; QA samples of 20-58. Treat differences under about 0.03 as noise.
- **LoCoMo uses 2 of 10 conversations; LongMemEval uses 24 questions;** MultiHop-RAG was downloaded but never run.
- **Groq free-tier limits:** 200,000 tokens per day and 8,000 per minute; this is why answer-quality numbers are on tiny samples and the improved system's QA is not yet measured.
- **Benchmarks run with the LLM-fallback switched off**; the default `Config` keeps it on.
- **`bench/results/improved_before_resolver_fix.json`** holds the pre-fix numbers for comparison; do not mix them with `improved.json`.
- The healer, bitemporal logic and Memgraph export are covered by tests / the demo but are **not exercised by the retrieval benchmarks**.

---

## 7. How to reproduce

```bash
# environment (GPU build of PyTorch)
./.venv/Scripts/python -m pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126 --force-reinstall --no-deps
./.venv/Scripts/python -m pip install peft            # needed by Jina v5

# unit tests
./.venv/Scripts/python tests/test_units.py
./.venv/Scripts/python tests/test_error_injection.py

# prove the indexed resolver builds the identical graph
./.venv/Scripts/python -m bench.test_equiv --dataset hotpotqa --passages 300

# all five benchmarks, all systems, linking modes, dev/test tuning (retrieval only, zero LLM tokens)
./.venv/Scripts/python -m bench.run_improved --datasets hotpotqa 2wikimultihopqa musique locomo lme --sweep
./.venv/Scripts/python -m bench.run_improved --datasets hotpotqa 2wikimultihopqa musique locomo lme --model knowledgator/gliner-relex-large-v1.0 --tag _large

# GLiNER batching / fp16 micro-benchmark
./.venv/Scripts/python -m bench.micro_gliner --passages 96

# answer quality with Groq (needs GROQ_API_KEY in .env and daily token quota)
./.venv/Scripts/python -m bench.run_rag --dataset hotpotqa --n 100 --nqa 20
./.venv/Scripts/python -m bench.run_memory --bench locomo --convs 2 --nqa 60
./.venv/Scripts/python -m bench.run_memory --bench lme --n 24

# rebuild bench/REPORT.md from bench/results/*.json
./.venv/Scripts/python bench/report.py
```

Tips: close heavy apps first (the machine runs close to its RAM limit; a background run was killed once for memory). Set `KG_DEVICE=cpu` to force CPU.
Run the offline demo without any API call: `GROQ_API_KEY= ANTHROPIC_API_KEY= python run_demo.py`.

### File map (what lives where)

| Path | Purpose |
|---|---|
| `kg_poc/` | The system: `pipeline.py`, `resolver.py`, `graph.py`, `temporal.py`, `healer.py`, `label_store.py`, `extractor.py`, `llm.py`, `metrics.py`, ... |
| `bench/common.py`, `accel.py` | Metrics, token-accounted Groq client, BM25, RRF; extraction/embedding caches, Jina retriever, graph signature |
| `bench/kg_index.py` | The system as a retriever (graph build, query linking, personalised PageRank) |
| `bench/run_rag.py`, `run_memory.py` | Original benchmark runs (retrieval + LLM answer quality) |
| `bench/run_improved.py`, `test_equiv.py`, `micro_gliner.py` | Improvement-round experiments, equivalence proof, GLiNER micro-benchmark |
| `bench/results/` | Raw JSON results and caches (`extract_cache_*.pkl`, `emb_cache/`, `groq_cache.json`) |
| `bench/REPORT.md` | Generated tables |
| `IMPROVEMENTS.md` | This file |

---

## 8. Entry template (copy for the next change)

```markdown
### YYYY-MM-DD: short title
- **What changed:** ...
- **Why:** the measured problem it addresses (cite the number)
- **Evidence:** benchmark, sample size, before -> after, results file
- **Regression check:** tests / demo diff / equivalence test result
- **Files:** ...
- **Caveats:** ...
```
