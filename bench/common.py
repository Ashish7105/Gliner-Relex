"""Shared benchmark utilities: metrics, token-accounted + cached Groq client, BM25, dense index, fusion, timing."""
from __future__ import annotations

import json
import math
import os
import re
import string
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kg_poc.config import load_env  # noqa: E402
from kg_poc.util import sha  # noqa: E402

load_env()
DATA = ROOT / "bench" / "data"
RESULTS = ROOT / "bench" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- metrics (SQuAD style)
def norm_answer(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred: str, gold: str) -> float:
    p, g = norm_answer(pred).split(), norm_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


def em_score(pred: str, gold: str) -> float:
    return float(norm_answer(pred) == norm_answer(gold))


def best_over(fn, pred: str, golds: list[str]) -> float:
    return max(fn(pred, g) for g in golds) if golds else 0.0


# ----------------------------------------------------------------------------- timing
class Timer:
    """Accumulating named timers (seconds + call counts) for profiling."""

    def __init__(self):
        self.t = defaultdict(float)
        self.n = defaultdict(int)

    def wrap(self, obj, name: str, label: str):
        fn = getattr(obj, name)

        def inner(*a, **k):
            s = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.t[label] += time.perf_counter() - s
                self.n[label] += 1
        setattr(obj, name, inner)

    def add(self, label: str, dt: float):
        self.t[label] += dt
        self.n[label] += 1

    def report(self) -> dict:
        return {k: dict(seconds=round(v, 2), calls=self.n[k]) for k, v in sorted(self.t.items(), key=lambda x: -x[1])}


# ----------------------------------------------------------------------------- Groq (token accounted, throttled, cached)
class Groq:
    def __init__(self, model: str = "openai/gpt-oss-120b", cache_name: str = "groq_cache.json", tpm: int = 7000):
        self.model, self.tpm = model, tpm
        self.key = os.environ["GROQ_API_KEY"]
        self.cache_path = RESULTS / cache_name
        self.cache = json.loads(self.cache_path.read_text(encoding="utf-8")) if self.cache_path.exists() else {}
        self.window: deque = deque()          # (timestamp, tokens)
        self.stats = Counter()
        self.latency = 0.0

    def _throttle(self, est: int):
        while True:
            now = time.time()
            while self.window and now - self.window[0][0] > 60:
                self.window.popleft()
            if sum(t for _, t in self.window) + est <= self.tpm:
                return
            time.sleep(max(1.0, 60 - (now - self.window[0][0]) + 0.5))

    def chat(self, system: str, user: str, max_tokens: int = 64, effort: str = "low") -> tuple[str, dict]:
        key = sha(self.model + system + user + str(max_tokens) + effort, 20)
        if key in self.cache:
            e = self.cache[key]
            self.stats["cached_calls"] += 1
            self._count(e["usage"])
            return e["text"], e["usage"]
        est = int((len(system) + len(user)) / 3.2) + max_tokens + 100
        for attempt in range(6):
            self._throttle(est)
            body = json.dumps(dict(model=self.model, temperature=0, reasoning_effort=effort, max_completion_tokens=max_tokens + 150,
                                   messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])).encode()
            req = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", data=body, headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json", "User-Agent": "gliner-relex-poc"})
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    d = json.loads(r.read())
                dt = time.time() - t0
                u = d["usage"]
                usage = dict(prompt=u["prompt_tokens"], completion=u["completion_tokens"],
                             reasoning=(u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0), seconds=round(dt, 3))
                text = (d["choices"][0]["message"].get("content") or "").strip()
                self.window.append((time.time(), u["total_tokens"]))
                self.cache[key] = dict(text=text, usage=usage)
                self._count(usage)
                self.stats["live_calls"] += 1
                self.latency += dt
                return text, usage
            except urllib.error.HTTPError as e:
                msg = e.read().decode("utf-8", "ignore")[:200]
                if e.code == 429:
                    m = re.search(r"try again in ([\d.]+)(ms|s|m)", msg)
                    wait = float(m.group(1)) * {"ms": 0.001, "s": 1, "m": 60}[m.group(2)] if m else 20
                    self.stats["rate_limited"] += 1
                    print(f"[groq] 429 -> sleeping {wait + 1:.0f}s :: {msg[:90]}")
                    if "per day" in msg or "TPD" in msg:
                        self.save()
                        raise RuntimeError("Groq daily token limit reached: " + msg)
                    time.sleep(wait + 1)
                else:
                    print(f"[groq] HTTP {e.code}: {msg}")
                    time.sleep(3)
            except Exception as e:
                print(f"[groq] {e.__class__.__name__}: {e}")
                time.sleep(3)
        return "", dict(prompt=0, completion=0, reasoning=0, seconds=0)

    def _count(self, u: dict):
        self.stats["prompt_tokens"] += u["prompt"]
        self.stats["completion_tokens"] += u["completion"]
        self.stats["reasoning_tokens"] += u.get("reasoning", 0)
        self.stats["calls"] += 1

    def save(self):
        self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")


QA_SYSTEM = ("Answer the question using only the context. Reply with ONLY the short answer (a few words, no sentence, no explanation). "
             "If the context does not contain the answer, reply: unknown")


def qa_prompt(question: str, contexts: list[str], max_chars: int = 700) -> str:
    ctx = "\n".join(f"[{i + 1}] {c[:max_chars]}" for i, c in enumerate(contexts))
    return f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"


# ----------------------------------------------------------------------------- retrieval primitives
class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.tok = [re.findall(r"\w+", d.lower()) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(len(t) for t in self.tok) / max(len(self.tok), 1)
        df = Counter(w for t in self.tok for w in set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = [Counter(t) for t in self.tok]

    def scores(self, query: str) -> np.ndarray:
        q = re.findall(r"\w+", query.lower())
        out = np.zeros(len(self.tok))
        for i, (tf, toks) in enumerate(zip(self.tf, self.tok)):
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf.get(w, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(toks) / self.avg))
            out[i] = s
        return out


def rrf(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None) -> list[int]:
    sc = defaultdict(float)
    for w, r in zip(weights or [1.0] * len(rankings), rankings):
        for rank, idx in enumerate(r):
            sc[idx] += w / (k + rank + 1)
    return [i for i, _ in sorted(sc.items(), key=lambda x: -x[1])]


def topk(scores: np.ndarray, k: int) -> list[int]:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return [int(i) for i in idx[np.argsort(-scores[idx])]]


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(ranked[:k]) & gold) / len(gold)
