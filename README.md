# GLiNER-Relex → Knowledge Graph: working POC, benchmarks and improvements

Implements the guide "GLiNER-Relex: Turning Text into a Knowledge Graph" (sections 8, 12, 13, 14, 15) end to end, then measures
whether the resulting graph helps retrieval on five public benchmarks and records every improvement made.
Real model: `knowledgator/gliner-relex-base-v1.0` (swap with `--model large|multi`).

**Study material:** `GLiNER-Relex_Study_Cookbook.docx` is the complete walkthrough (fundamentals, diagrams, the full pipeline, which code is
where, the benchmarks, every improvement, before/now numbers, Q&A). `IMPROVEMENTS.md` is the running log (metrics ledger, change log,
failed experiments, roadmap). `bench/REPORT.md` holds the auto-generated result tables.

Last updated: 2026-12-02.

## Contents
[Setup](#setup-fresh-clone) · [Quick start](#quick-start) · [How it works](#how-it-works-pipeline) · [Guide → code](#guide-section--code) ·
[File map](#what-is-where-file-map) · [Benchmarks and results](#benchmarks-and-results) · [Research, problems and fixes](#research-problems-and-how-they-were-solved) ·
[Improvements](#what-was-improved-details-and-evidence-in-improvementsmd-and-the-cookbook) · [Outputs](#outputs-output) · [Honest notes](#honest-quality-notes)

## Setup (fresh clone)

```bash
git clone https://github.com/Ashish7105/Gliner-Relex.git && cd Gliner-Relex
python -m venv .venv
.venv\Scripts\activate                       # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt              # NVIDIA GPU: install the CUDA build of torch first (see requirements.txt)
copy .env.example .env                       # Linux/macOS: cp .env.example .env   (all keys are optional)
python -m bench.download_data                # only needed for the benchmarks (about 70 MB, git-ignored)
```

**Secrets:** `.env` is git-ignored and was never committed. `.env.example` lists every variable the code reads:

| Variable | Needed for | If missing |
|---|---|---|
| `GROQ_API_KEY` | LLM fallback / reasoner (first choice) and benchmark answer generation (`bench/run_rag.py`, `run_memory.py`) | falls back to Anthropic, then to the offline rule-based reasoner |
| `GROQ_MODEL` | override the Groq model (default `openai/gpt-oss-120b`) | default used |
| `ANTHROPIC_API_KEY` | LLM fallback when no Groq key (`pip install anthropic`) | offline reasoner |
| `KG_DEVICE` | set to `cpu` to force CPU | GPU auto-detected |

`python run_demo.py` and every retrieval benchmark run **with no keys at all** (zero LLM tokens). Keys matter only for the LLM fallback and the answer-quality runs.
First run downloads the models from Hugging Face (`gliner-relex-base-v1.0`, MiniLM, and for the benchmarks Jina v5).

**Not in the repo (regenerated or downloaded):** `.venv/`, `.env`, `bench/data/*.json` (use `bench.download_data`), `bench/results/emb_cache/` and
`extract_cache_*.pkl` (rebuilt automatically on the first benchmark run; they make later runs take seconds instead of minutes). Raw result JSONs, logs and `bench/REPORT.md` **are** in the repo.

## Quick start

```
.venv\Scripts\python run_demo.py                  # sample corpus -> graph, healing, metrics, exports in .\output
.venv\Scripts\python run_demo.py --approve-all    # simulate a human approving the review queue
.venv\Scripts\python run_demo.py --tune           # per-relation threshold tuning against data\gold.json
.venv\Scripts\python run_demo.py --data <folder>  # your own .eml / .txt (email or chat) / .pdf files
.venv\Scripts\python run_demo.py --model large    # large | multi | base (default)
.venv\Scripts\python tests\test_units.py          # model-free unit tests
.venv\Scripts\python tests\test_error_injection.py  # section 15.12 error-injection test (7 injected defects)
```
Open `output\graph.html` for the interactive graph (as-of date slider, provenance toggle, profiles, review queue).
Both test files pass (re-verified 2026-11-19).

Benchmarks and improvement experiments (retrieval metrics cost zero LLM tokens):
```
.venv\Scripts\python -m bench.test_equiv --dataset hotpotqa --passages 300      # indexed resolver builds the identical graph
.venv\Scripts\python -m bench.run_improved --datasets hotpotqa 2wikimultihopqa musique locomo lme --sweep
.venv\Scripts\python -m bench.micro_gliner --passages 96                         # GLiNER batching / fp16 micro-benchmark
.venv\Scripts\python -m bench.run_rag --dataset hotpotqa --n 100 --nqa 20        # answer quality (needs GROQ_API_KEY quota)
.venv\Scripts\python -m bench.run_memory --bench lme --n 24                      # still pending: Groq daily cap
.venv\Scripts\python bench\report.py                                             # rebuild bench\REPORT.md
```
Set `KG_DEVICE=cpu` to force CPU (the GPU build of PyTorch is auto-detected otherwise). Close heavy apps before benchmarking: the machine has 15 GB RAM.

## How it works (pipeline)

```
raw files ──► 1 clean + chunk ──► 2 pick labels ──► 3 GLiNER-Relex ──► 4 score check ──┬─(low)─► 5 LLM fallback (validate, ONE rerun)
 .eml .txt     preprocess.py       label_store.py     extractor.py       pipeline.py    │                    │
 .pdf                                                                                  └─(ok)──► 6 verify band 0.5-0.75
                                                                                                          │
   self-healing (healer.py) ◄── knowledge graph (graph.py) ◄── 8 bitemporal write (temporal.py) ◄── 7 entity resolution (resolver.py)
                                        │
                      exports: graph.json / graph.cypher (Memgraph) / graph.ttl (RDF-star) / graph.html
                                        │
                      retrieval use: Jina dense + Personalised PageRank, fused by RRF   (bench/kg_index.py, bench/accel.py)
```
Everything in steps 1-8 is `Pipeline.process_chunk()` in `kg_poc/pipeline.py`; the other files are the parts it calls.

## Guide section → code

| Guide | What it says | Where |
|---|---|---|
| 8.1 / 9 | Clean emails/chats/PDFs, pronouns → names, chunk 150-250 words | `kg_poc/preprocess.py` |
| 10 | Starter extraction (`model.inference`, "other" label, thresholds) | `kg_poc/extractor.py`, `pipeline.py` |
| 12.3 / 12.4 | Label store record design, hybrid retrieval, core set, status filter | `kg_poc/label_store.py` |
| 12.5 | Score check (no triples, low best score, "other" share, isolated), skip no-fact chunks | `Pipeline.score_check` |
| 12.1 / 12.9 | LLM fallback → validate against source sentence → upsert candidate → ONE rerun → review queue | `Pipeline._fallback`, `kg_poc/llm.py` |
| 12.2 / 12.8 / 12.6 | Dedupe new labels, head/tail type constraints, promote / prune / snapshot | `LabelStore.upsert_or_merge / lifecycle / snapshot` |
| 8.8 | Triples scoring 0.5-0.75 are verified, else to review | `Pipeline._verify_band` |
| 13.3 - 13.9 | Opaque entity IDs, Mention/Alias/RESOLVES_TO, name parts, decision bands, POSSIBLE_SAME_AS | `kg_poc/graph.py`, `kg_poc/resolver.py` |
| 13.6 | Email/org/role/thread/neighbour/profile-similarity signals | `Resolver.signals` |
| 13.10 | Template profile summaries + embeddings, batch refresh on `pending_changes` | `kg_poc/profiles.py` |
| 13.11 | Merge (re-point, mark `merged`, never delete) and split, reversible | `Healer._merge / _split` |
| 14 | valid_from/till + created/updated, basis & precision, functional relations, out-of-order guard, retract vs close | `kg_poc/temporal.py` |
| 14.6 | Now / valid-on / known-on queries | `temporal.facts_now / facts_valid_on / facts_known_on` |
| 15 | Detectors → issue queue → explorer → reasoner → verifier → executor (ChangeSets, undo) → learner, safety rails, rollout modes | `kg_poc/healer.py` |
| 15.12 / 13.13 | Orphan / duplicate / false-merge rates, P/R, error-injection test | `kg_poc/metrics.py`, `tests/` |
| 7 / 13.4 | Memgraph Cypher + schema, RDF-star export | `Graph.export_cypher / export_turtle_star` |

## What is where (file map)

| Path | Purpose |
|---|---|
| `run_demo.py` | Entry point: runs the pipeline on `data/`, heals, measures, writes `output/` |
| `kg_poc/pipeline.py` | `Pipeline`: the conductor (`ingest`, `process_chunk`, `_extract`, `score_check`, `_fallback`, `_verify_band`, `_commit`) |
| `kg_poc/preprocess.py` | Email / chat / PDF parsing, pronoun replacement, chunking |
| `kg_poc/label_store.py` | Entity and relation label records, hybrid retrieval, dedupe, lifecycle, snapshots |
| `kg_poc/extractor.py` | The single GLiNER-Relex call (`GlinerExtractor.run`) |
| `kg_poc/llm.py` | Fallback reasoners: Groq, Anthropic, offline rule-based stand-in; `supported_by` source check |
| `kg_poc/resolver.py` | Entity resolution: name parsing, compatibility, context signals, decision bands |
| `kg_poc/graph.py` | In-memory property graph (Memgraph model), lazy indexes, fuzzy pool, Cypher / RDF-star export |
| `kg_poc/temporal.py` | Date parsing, bitemporal `write_fact`, time-travel reads |
| `kg_poc/profiles.py` | Entity profile summaries and embeddings |
| `kg_poc/healer.py` | Self-healing loop (detectors, issue queue, rules, verifier, ChangeSets, learner, kill switch) |
| `kg_poc/metrics.py` | Graph health metrics, P/R/F1, resolution metrics, threshold tuning |
| `kg_poc/config.py`, `util.py`, `viz.py`, `sample_data.py` | Settings and `.env` loader; helpers and `Embedder`; HTML graph; invented sample corpus |
| `bench/kg_index.py` | The graph as a retriever: alias query linking, Personalised PageRank, RRF fusion |
| `bench/accel.py` | On-disk GLiNER / embedding caches, Jina v5 retriever, `graph_signature` |
| `bench/common.py` | Metrics, BM25, RRF, token-accounted Groq client, timers |
| `bench/run_rag.py`, `run_memory.py` | Original benchmark runs (retrieval + LLM answer quality) |
| `bench/run_improved.py`, `test_equiv.py`, `micro_gliner.py` | Improvement-round experiments, equivalence proof, GLiNER micro-benchmark |
| `bench/download_data.py` | Downloads the benchmark datasets into `bench/data/` (git-ignored) |
| `bench/data/`, `bench/results/`, `bench/REPORT.md` | Datasets (downloaded), raw results and caches (caches git-ignored), generated tables |
| `tests/test_units.py`, `tests/test_error_injection.py` | Model-free unit tests; healer error-injection test |
| `memgraph_load.py` | Optional loader for `output/graph.cypher` (untested against a live server) |
| `IMPROVEMENTS.md` | Running improvement log, metrics ledger, roadmap |
| `GLiNER-Relex_Study_Cookbook.docx` | Complete study guide with diagrams |

## Benchmarks and results

Five public benchmarks, retrieval metric = mean Recall over the cutoffs (RAG sets @2/5/10; memory sets @3/5/8/10), zero LLM tokens:
HotpotQA (100 q), 2WikiMultiHopQA (100), MuSiQue (50), LoCoMo (231 q, 2 of 10 conversations), LongMemEval-oracle (24 q).
RAG sets use the HippoRAG protocol on a **reduced corpus**, so absolute numbers are higher than published ones; compare our own systems only.
Hardware for every number: Windows 11 laptop, 15 GB RAM, NVIDIA RTX 3050 Laptop 4 GB.

| Benchmark | Original (MiniLM + graph + BM25) | Jina dense only | **Now: Jina dense + graph** | Gain |
|---|---|---|---|---|
| HotpotQA | 0.797 | 0.887 | **0.887** | +0.090 |
| 2WikiMultiHopQA | 0.726 | 0.768 | **0.771** | +0.045 |
| MuSiQue | 0.546 | 0.662 | **0.664** | +0.118 |
| LoCoMo | 0.498 | 0.619 | **0.619** | +0.121 |
| LongMemEval | 0.740 | 0.823 | **0.826** | +0.086 |

| Speed | CPU, original | Now |
|---|---|---|
| HotpotQA ingest, 999 passages | 1,722 s | **about 90 s** (GPU + indexes + fixes) |
| Entity resolution, HotpotQA | 344 s | **about 14 s** |
| Query entity linking | 135 ms (GLiNER, GPU) | **about 0.05 ms** (alias dictionary) |
| LoCoMo ingest, 788 turns | 306 s | **about 52 s** |

**Honest reading:** most of the quality gain comes from the stronger embedder (Jina v5). The graph adds only +0.2 to +2.5 recall points over
strong dense retrieval (positive on 5 of 5 held-out test halves, but within noise on each); its clearest retrieval win is LoCoMo temporal
questions (graph alone 0.937 vs dense 0.841, Recall@8). The graph's real value, time-aware facts with provenance, contradiction handling and
self-healing, is not what recall benchmarks measure. Answer quality (LLM reader) has **not** been re-measured for the improved system.

## Research, problems and how they were solved

### The question we set out to answer
The POC builds a knowledge graph from text. The open question was **"does that graph make retrieval better than the standard approach (embeddings + keyword search)?"** and,
if not, what would. So the work was research-driven: find out how such systems are evaluated, pick fair benchmarks, measure honestly, then fix what the measurements expose.

### Research done (what, how, what it changed)
Web research (four searches, plus reading the benchmark repositories and model cards), then reading the data itself:

| Research | What we found | Decision it drove |
|---|---|---|
| State of the art on **LoCoMo / LongMemEval** and agent-memory systems (Mem0, Zep, Memobase) | Published scores are **vendor self-reports** with different judges, models and protocols (e.g. Mem0 about 92% on LoCoMo; Zep claiming 94.7% where a third party measured about 75%). There is no trustworthy shared leaderboard. | Do **not** compare to published numbers. Compare our own systems on the same data with the same metric, and say so. |
| **HippoRAG / GraphRAG** evaluation on HotpotQA, 2WikiMultiHopQA, MuSiQue (and MultiHop-RAG) | Graph-RAG papers evaluate *retrieval* with Recall@k on these multi-hop sets; HippoRAG shows the recipe our graph needs (entity seeds, Personalised PageRank, fuse with dense). | Use the **HippoRAG protocol** for three RAG benchmarks, retrieval metric = Recall@k (zero LLM tokens, so it is repeatable and free). Use Personalised PageRank for the graph retriever. |
| Memory benchmarks | LoCoMo (long dialogues, includes temporal and multi-hop questions) and LongMemEval (multi-session, knowledge update, temporal reasoning) are the two standard tests of *memory over time*, which is what bitemporal facts are meant for. | Add both, so the graph is tested where its design (time-aware facts, one node per person) should help. |
| Embedding models (`jina-embeddings-v5-text-small` model card) | A far stronger retriever than MiniLM-L6 at 1.4 GB in bf16 (fits the 4 GB GPU); licence is CC-BY-NC-4.0 and it needs `trust_remote_code`. | Use it as a **separate retrieval embedder**; keep MiniLM for cheap internal matching; flag the licence and remote-code risk. |
| Reading our own benchmark data | LoCoMo has the same first names thousands of times; the RAG sets have gold supporting passages we can score against. | Led directly to the resolver bug (below) and to seed-precision measurement. |

Published numbers are deliberately **not** quoted as a target anywhere in this repo.

### Problems found, cause, fix, measured result
Every row was found by measuring first (profiling or a benchmark), then fixed, then re-measured. Evidence files are in `bench/results/`.

| # | Problem (how it showed up) | Root cause | What we did | Before → now |
|---|---|---|---|---|
| 1 | Ingest too slow: HotpotQA 999 passages took 1,722 s | Profile: GLiNER inference 74% of time. The "isolated entities" fallback fired on **67 of 71 chunks**, running a second GLiNER pass each time | Config switches `fallback_enabled` / `fallback_on_isolated`; benchmarks run with them off (the product default keeps them on) | about **2x faster**, identical retrieval results |
| 2 | Still CPU-bound | CPU-only PyTorch installed | CUDA PyTorch, auto-detected (`KG_DEVICE=cpu` to override) | ingest **3.2x**, GLiNER **6.8x**, retrieval identical to 4 decimals |
| 3 | Graph was only on par with dense + BM25 | Weak embedder (MiniLM-L6) limited every dense-based system | Jina v5 as a separate retrieval embedder | dense recall **+0.04 to +0.20** (HotpotQA 0.777 → 0.887, LoCoMo 0.420 → 0.619). **The single biggest quality gain.** |
| 4 | Adding BM25 to the fusion lowered recall | With a strong dense model, keyword scores add noise | Dropped BM25 from fusion (dense + graph only) | recall up on **5 of 5** benchmarks |
| 5 | Entity resolution took 344 s on HotpotQA (20% of ingest) | `rels_of`, `doc_entities`, `mentions_of` scanned the whole graph on every call (quadratic) | Lazily built, incrementally updated indexes (`graph.py`) and a length-bucketed fuzzy pool (`resolver.py`); **proved the graph is identical** with `bench/test_equiv.py` (same content hash) | **344 s → about 14 s** (about 17-20x) |
| 6 | LoCoMo graph absurd: **421 "Caroline" and 372 "Melanie" nodes**; query seeds averaged 386 per question at 0.6% precision | A bare first name scored 0.6 on name compatibility → 0.55 × 0.6 + 0.3 = 0.63, below the 0.65 link threshold → a new entity for every mention; once two existed the "unique" bonus vanished and nothing could ever link again | An exact whole-name match now scores 1.0 (`resolver.py::name_compat`); dialogue turns are ingested as chat with the speaker as sender so the speaker is resolved first | LoCoMo entities **2,160 → 657**, seed precision 1.2% → 37%, seeds per question 155 → 3.9, graph build 59 s → 8 s. `run_demo.py` output is byte-identical before/after and both test files pass |
| 7 | Each question needed a GLiNER call just to find its entities (135 ms on GPU, 550-1,100 ms on CPU) | Query linking reused the extractor | Model-free alias-dictionary lookup: longest-first n-gram match against the graph's aliases | **about 0.05 ms**; gold-entity hit rate matches or beats GLiNER on **4 of 5** benchmarks (LoCoMo is slightly lower: 0.92 vs 0.95) |
| 8 | Every experiment re-ran GLiNER for minutes | No caching | On-disk GLiNER-output and embedding caches (`bench/accel.py`) | re-ingest in seconds; graphs can be diffed (`graph_signature`) |
| 9 | Is fusion tuning worth it? | Risk of fitting noise | 432-config grid on a **dev half**, reported on a **held-out test half** (split by CRC32 of the question text) | tuned fusion **not clearly better** than plain dense + graph, so the simple setting stays |

### What we tried that did **not** work (kept so nobody repeats it)
BM25 fused with Jina (hurts) · temporal-question fallback to dense + BM25 (no gain) · GLiNER batching on the 4 GB GPU (**6-12x slower**, out-of-memory warnings) ·
GLiNER fp16 (no reliable speedup, changes 0.1-0.2% of outputs) · `gliner-relex-large` at base thresholds (fewer entities, no gain, **about 7x slower**) · graph alone as the retriever (below dense).

### How the benchmarking was done (so the numbers can be trusted, and checked)
* **Systems compared on identical data:** plain dense · dense + BM25 · our graph alone · graph fused with dense (RRF, k = 60) · the original system (MiniLM + graph + BM25) as the baseline.
* **Metric:** mean Recall@k over the benchmark's cutoffs (RAG: @2/5/10; memory: @3/5/8/10). It costs zero LLM tokens, so it is free to repeat.
* **Splits:** questions are split into dev/test by `crc32(question)`; anything tuned is tuned on dev and **reported on test**.
* **Samples (small, on purpose, stated everywhere):** HotpotQA 100 q, 2Wiki 100, MuSiQue 50, LoCoMo 231 q (2 of 10 conversations), LongMemEval-oracle 24 q.
  RAG sets use a **reduced corpus** (the union of sampled questions' passages), so absolute recall is higher than published; only comparisons between our systems are valid.
* **Answer quality (LLM reader, Groq `gpt-oss-120b`):** measured **only for the original system** on 20-58 questions; the improved system's answer quality is **not yet measured** (Groq free-tier daily cap).
* **Equivalence proof:** the speed-ups (indexes, fuzzy pool, caching) are guarded by `bench/test_equiv.py`: identical graph hash (1,694 entities / 2,700 aliases / 1,386 relations / 2,227 mentions), 9.99 s → 1.6 s on 300 passages.

### Why it got better (the short version)
1. **A much stronger embedder** carried most of the recall gain (+0.04 to +0.20). Without it, the graph was only level with dense + BM25.
2. **A correct graph on dialogue data** (one node per person instead of hundreds) made the graph signal usable instead of noise.
3. **Less wasted work** (no redundant second GLiNER pass, GPU, indexed lookups, caches, model-free query linking) cut ingest from about 29 minutes to about 1.5 minutes on HotpotQA.
4. **Fair evaluation** (dev/test, same data for every system, refuting ideas that did not help) means each claim above has a results file behind it.

**Is it "better than everything"? No, and we do not claim that.** The graph adds only +0.2 to +2.5 recall points over strong dense retrieval (positive on 5 of 5 test halves, but within noise on each).
It is **not** compared against published systems (different protocols), answer quality is unmeasured for the improved system, and samples are small. What it does offer beyond a vector index is time-aware facts with
provenance, contradiction handling and a reversible self-healing loop, which recall benchmarks do not measure. The full reasoning is in chapter 24 of the cookbook.

## What was improved (details and evidence in `IMPROVEMENTS.md` and the cookbook)

1. **Profiling and wasted work**: the "isolated entities" fallback ran a second GLiNER pass on 67 of 71 chunks; benchmarks now switch it off (about 2x faster, identical results).
2. **GPU**: CUDA PyTorch, auto-detected (3.2x ingest; GLiNER 6.8x). Retrieval identical to the CPU run.
3. **Jina v5 retrieval embedder**: the biggest quality gain (dense recall +0.09 to +0.20). Non-commercial licence (CC-BY-NC-4.0).
4. **BM25 dropped from fusion**: with a strong embedder it lowered recall on 5 of 5 benchmarks.
5. **Indexed graph lookups + fuzzy-name pool**: resolution 344 s to about 14 s; proven to build the identical graph (`bench/test_equiv.py`).
6. **Extraction / embedding cache**: experiments re-run in seconds to minutes.
7. **Resolver bug fixed ("Caroline x421")**: a bare first name scored 0.63 (< 0.65 link threshold), creating a new entity per mention; exact whole-name match now scores 1.0 and dialogue is ingested with the speaker as sender. LoCoMo entities 2,160 to 657, seed precision 1.2% to 37%.
8. **Alias-dictionary query linking**: model-free, about 0.05 ms, hit rate matches or beats GLiNER on 4 of 5 benchmarks.
9. **Honest tuning**: 432-config fusion grid on a dev half, reported on a held-out half; tuned fusion was not clearly better, so the simple setting stays.
10. **Tried and rejected**: BM25 fusion with Jina, temporal fallback, GLiNER batching on 4 GB (6-12x slower), fp16 (no gain), GLiNER-large at default thresholds (7x slower, no gain).

## Outputs (`output/`)
`graph.json` · `graph.cypher` (Memgraph schema + MERGE/CREATE statements) · `graph.ttl` (RDF-star) · `graph.html` ·
`metrics.json` (before/after healing + evaluation) · `chunk_log.json` (labels retrieved vs fired per chunk) · `label_store/` (snapshots).

## Choices and deviations you should know about
* **Graph store:** in-memory property graph with exactly the Memgraph model of section 13. Live Memgraph loading
  (`memgraph_load.py`) is written but **untested** - no server was available.
* **LLM:** `make_reasoner()` picks, in order: Groq when `GROQ_API_KEY` is set in `.env` (default model `openai/gpt-oss-120b`), Anthropic when
  `ANTHROPIC_API_KEY` is set (`claude-haiku-5-5`, needs `pip install anthropic`), otherwise a small rule-based `OfflineReasoner`. The offline stand-in exists
  to exercise the path, it is not a substitute for a real LLM. An LLM proposal is only accepted if both entities occur in one source sentence.
* **Benchmarks run with the LLM fallback switched off** (`fallback_enabled=False`); the default `Config` keeps it on.
* **Rule-based additions** beyond the guide: a date finder and join/left → `works at` triples (the guide itself says start/end cues should be rule-based).
* **Estimated dates never close real facts** (document-date estimates can't close or be closed by stated dates) - added after seeing a false
  triple close two true ones during testing.
* Healer action `add_fact` (orphan repair) and `clear_date` are extensions to the guide's action list.
* The "Jev-style Choice model" is a plug-in point (`BaseReasoner.choose`), not implemented.
* `.env` holds API keys: never commit or share it.

## Honest quality notes
* **Sample corpus (base model):** the corpus is tiny and invented and the gold set (`data/gold.json`) has 10 triples, so P/R numbers are illustrative only
  (precision 0.30, recall 0.60, F1 0.40; false-merge rate 0.0). Expect better with `--model large` after re-tuning thresholds; measure on 50-100 of your own labelled chunks (`--tune`).
* Known residual errors: some false `works at` triples (e.g. "Rao sent the invoice to Docfyn"), NER type noise ("Google Ads" as campaign and product,
  "finance team" as role). The healer flags the conflicting ones; the rest need the larger model or a labelled threshold tune.
* **Benchmarks:** small samples (test halves of 12-125 questions; QA samples of 20-58), reduced corpora, LoCoMo uses 2 of 10 conversations, MultiHop-RAG was downloaded but never run.
  Treat differences under about 0.03 as noise. Published SOTA figures use different protocols and are mostly vendor self-reports; do not compare directly.
* The healer, bitemporal logic and Memgraph export are covered by the tests and the demo but are **not exercised by the retrieval benchmarks**.
* Jina v5 is non-commercial (CC-BY-NC-4.0) and loads remote code (`trust_remote_code`); plan a commercially licensed embedder and pin a revision before any production use.

## Next steps (full roadmap in `IMPROVEMENTS.md`)
Answer-quality run for the improved system; larger samples with confidence intervals; query-time relation matching (fact retrieval); using bitemporal
facts for temporal and knowledge-update questions; a regression test for the name cascade; testing `memgraph_load.py` against a live Memgraph.
