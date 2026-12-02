"""Central configuration for the GLiNER-Relex knowledge-graph POC (guide sections 8, 12, 13, 14, 15)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path | None = None) -> None:
    """Tiny .env loader (no extra dependency)."""
    p = path or ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(k.strip(), v)


@dataclass
class Config:
    # --- model (section 2) ---
    model_name: str = "knowledgator/gliner-relex-base-v1.0"   # base = laptop/CPU; large-v1.0 for quality
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- chunking (section 8 step 2) ---
    chunk_words: int = 180
    chunk_overlap: int = 30

    # --- thresholds (section 4 / 8 / 10) ---
    entity_threshold: float = 0.4
    relation_threshold: float = 0.6
    repair_relation_threshold: float = 0.35      # orphan repair pass (section 8 step 6)
    review_band: tuple = (0.5, 0.75)             # triples here go to verification (section 8 step 8)
    per_relation_threshold: dict = field(default_factory=dict)   # filled by tuning

    # --- label retrieval (section 12.4) ---
    top_k_entity: int = 12
    top_k_relation: int = 12
    core_entities: tuple = ("person", "organization", "location", "date")
    label_merge_similarity: float = 0.86          # dedupe new labels against store (12.2)
    promote_after_uses: int = 3
    promote_min_avg_score: float = 0.7

    # --- score check (section 12.5) ---
    low_best_score: float = 0.5
    high_other_share: float = 0.4
    max_llm_calls_per_day: int = 200
    fallback_enabled: bool = True        # master switch for the LLM-fallback + rerun path (12.1); off for bulk indexing without an LLM
    fallback_on_isolated: bool = True    # guide 12.5 lists isolated entities as a fallback trigger; costs a 2nd GLiNER pass

    # --- entity resolution (section 13.7) ---
    resolve_high: float = 0.65
    resolve_possible: float = 0.40
    resolve_margin: float = 0.10
    profile_similarity_min: float = 0.5
    summary_refresh_after: int = 3

    # --- temporal (section 14) ---
    estimate_valid_from_from_doc_date: bool = True

    # --- healing (section 15) ---
    heal_mode: str = "auto_medium"        # detect_only | propose_only | auto_low | auto_medium
    heal_max_attempts: int = 3
    heal_auto_conf_medium: float = 0.8
    heal_weak_fact_floor: float = 0.6
    heal_stale_days: int = 180
    heal_daily_high_risk_cap: int = 20
    heal_kill_switch_undo_rate: float = 0.3

    # --- paths ---
    out_dir: Path = ROOT / "output"
    data_dir: Path = ROOT / "data"


load_env()
