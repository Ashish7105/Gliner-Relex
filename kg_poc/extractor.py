"""GLiNER-Relex wrapper (guide section 10): text + label list in, entities + (head, relation, tail, score) out."""
from __future__ import annotations

import warnings
from dataclasses import dataclass


@dataclass
class Ent:
    start: int
    end: int
    text: str
    label: str
    score: float


@dataclass
class Triple:
    head: int                 # index into entity list
    tail: int
    relation: str
    score: float
    source: str = "gliner"    # gliner | llm | header | repair
    support: str = ""         # supporting sentence (12.8: store the supporting span)


class GlinerExtractor:
    def __init__(self, model_name: str):
        warnings.filterwarnings("ignore")
        from gliner import GLiNER
        import os
        import torch
        self.device = os.environ.get("KG_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GLiNER.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.calls = 0

    def run(self, text: str, ent_labels: list[str], rel_labels: list[str], ent_thr: float, rel_thr: float):
        """Returns (entities, triples). Duplicate (head, tail, relation) triples emitted by the model are merged."""
        self.calls += 1
        ents_raw, rels_raw = self.model.inference(
            texts=[text], labels=ent_labels, relations=rel_labels, threshold=ent_thr,
            relation_threshold=rel_thr, flat_ner=True, return_relations=True)
        ents = [Ent(e["start"], e["end"], e["text"], e["label"], float(e["score"])) for e in ents_raw[0]]
        key = {(e.start, e.end): i for i, e in enumerate(ents)}
        best: dict[tuple, Triple] = {}
        for r in rels_raw[0]:
            h = key.get((r["head"]["start"], r["head"]["end"]))
            t = key.get((r["tail"]["start"], r["tail"]["end"]))
            if h is None or t is None or h == t:
                continue
            k = (h, t, r["relation"])
            if k not in best or r["score"] > best[k].score:
                best[k] = Triple(h, t, r["relation"], float(r["score"]))
        return ents, list(best.values())
