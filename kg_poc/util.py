"""Small shared helpers: normalisation, ids, time, embeddings."""
from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timezone

import numpy as np


def canon(s: str) -> str:
    """Normalised name used for aliases (guide section 10 `canon`)."""
    return re.sub(r"\W+", " ", s.lower()).strip()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def sha(s: str, n: int = 12) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]


def now_iso(override: str | None = None) -> str:
    """One ISO-8601 UTC format everywhere (14.3 rule 9)."""
    return override or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / d) if d else 0.0


class Embedder:
    """Sentence-transformers embedder with a deterministic hashing fallback (works offline)."""

    def __init__(self, model_name: str | None = None):
        self.dim = 384
        self.model = None
        if model_name:
            try:
                from sentence_transformers import SentenceTransformer
                import os
                import torch
                dev = os.environ.get("KG_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
                self.model = SentenceTransformer(model_name, device=dev)
                self.dim = self.model.get_sentence_embedding_dimension()
            except Exception as exc:  # offline / missing model
                print(f"[embedder] falling back to hashing embeddings ({exc.__class__.__name__})")

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.model is not None:
            return np.asarray(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out

    def one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]
