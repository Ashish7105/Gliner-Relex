"""Download the benchmark datasets into bench/data/ (they are git-ignored because they total about 70 MB).

    python -m bench.download_data                 # the five benchmarks used in the reports
    python -m bench.download_data --also-multihoprag

Sources (all public):
  * HotpotQA / 2WikiMultiHopQA / MuSiQue in the HippoRAG-2 format: huggingface.co/datasets/osunlp/HippoRAG_2
  * LoCoMo (10 long conversations):                                  github.com/snap-research/locomo
  * LongMemEval, cleaned, `oracle` variant:                          huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
  * MultiHop-RAG (downloaded in the original study but never evaluated): github.com/yixuantt/MultiHop-RAG
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
HF_HIPPO = "https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/main/{}.json"

FILES: dict[str, str] = {}
for name in ("hotpotqa", "musique", "2wikimultihopqa"):
    FILES[f"hipporag_{name}.json"] = HF_HIPPO.format(name)
    FILES[f"hipporag_{name}_corpus.json"] = HF_HIPPO.format(f"{name}_corpus")
FILES["locomo10.json"] = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
FILES["longmemeval_oracle.json"] = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json")

OPTIONAL = {
    "multihoprag_queries.json": "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/MultiHopRAG.json",
    "multihoprag_corpus.json": "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/corpus.json",
}


def fetch(name: str, url: str, force: bool) -> None:
    dest = DATA / name
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  have  {name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"  get   {name} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "gliner-relex-poc-bench"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    print(f"        {dest.stat().st_size / 1e6:.1f} MB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--also-multihoprag", action="store_true", help="also fetch MultiHop-RAG (not used by the reports)")
    a = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    todo = dict(FILES)
    if a.also_multihoprag:
        todo.update(OPTIONAL)
    failed = []
    for n, u in todo.items():
        try:
            fetch(n, u, a.force)
        except Exception as e:  # noqa: BLE001 - report and continue
            failed.append(n)
            print(f"  FAIL  {n}: {e}", file=sys.stderr)
    print("done" if not failed else f"done with {len(failed)} failure(s): {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
