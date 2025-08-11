"""
@File: memory_game$.py
@Author: 10045
@Date: 2025/7/25
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import json
import numpy as np
from datetime import datetime, timezone

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========
from .memory_base import MemoryModule

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
__all__ = [
    "register_game_memory",
    "add_game_experience",
    "retrieve_similar_experiences",
    "adjust_profile_risk_trust",
]

# ===================================================================
#                             METHOD
# ===================================================================
def register_game_memory(memory: MemoryModule, *, namespace: str = "gm") -> None:
    """Ensure that a semantic/faiss + sqlite procedural index exists."""
    index_name = f"{namespace}_exp"
    if memory.has_index(index_name):
        return

    memory.register_index(
        MemoryIndex(
            name=index_name,
            description="PSRO game experience: scene, joint_action, σ, reward, equilibrium flag",
            modalities=["semantic", "procedural"],
            flush_threshold=10,  # default from M3 spec
        )
    )

def add_game_experience(
    memory: MemoryModule,
    scene_id: str,
    joint_action: Dict[str, Any],
    reward_vec: Dict[str, float],
    sigma_snapshot: Dict[str, List[float]],
    equilibrium_flag: bool,
    *,
    namespace: str = "gm",
    meta: Dict[str, Any] | None = None,
) -> None:
    """Serialize & store a single game step into the gm_exp index."""
    register_game_memory(memory, namespace=namespace)
    payload = {
        "scene": scene_id,
        "joint_action": joint_action,
        "reward_vec": reward_vec,
        "sigma": sigma_snapshot,
        "equilibrium": equilibrium_flag,
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if meta:
        payload.update(meta)

    memory.add_to_procedural(index=f"{namespace}_exp", data=json.dumps(payload))

def retrieve_similar_experiences(
    memory: MemoryModule,
    query_embedding: List[float],
    *,
    k: int = 3,
    namespace: str = "gm",
    score_threshold: float = 0.8,
) -> List[Tuple[str, float]]:
    """Return top‑k serialized experience strings with score ≥ threshold."""
    if not memory.has_index(f"{namespace}_exp"):
        return []
    results = memory.search_semantic(
        index=f"{namespace}_exp", query_vec=query_embedding, k=k
    )
    return [(doc, score) for doc, score in results if score >= score_threshold]

def adjust_profile_risk_trust(
    profile,
    recent_rewards: List[float],
    sla_breaches: int,
    *,
    risk_update_lambda: float = 0.1,
    trust_decay_rate: float = 0.05,
    risk_var_window: int = 20,
    sla_window: int = 20,
):
    """Dynamically adjust profile.psych.{risk_tolerance, trust_score}."""
    if not hasattr(profile, "psych"):
        return

    # --- risk tolerance λ adjust ---
    if recent_rewards:
        var = float(np.var(recent_rewards[-risk_var_window:]))
        # Map variance -> λ in [0,0.5] using logistic‑like curve
        new_lambda = min(0.5, 0.5 / (1 + np.exp(-risk_update_lambda * (var - 1))))
        profile.psych.risk_tolerance = new_lambda

    # --- trust score τ adjust ---
    breach_rate = sla_breaches / max(1, sla_window)
    new_tau = max(0.0, profile.psych.trust_score - breach_rate * trust_decay_rate)
    profile.psych.trust_score = new_tau

# ===================================================================
#                             CLASS: ClassName
# ===================================================================

# ------------------------------------------------------------------ #
#                       Constructor
# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
#                       Public API Methods
# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
#                       Internal Methods
# ------------------------------------------------------------------ #

# ---------- ... ----------

# ~~~~~~ ... ~~~~~~

# >>>>>> ... <<<<<<

# ------------------------------------------------------------------ #
#                       Utility Methods / Static Helpers
# ------------------------------------------------------------------ #

# ===================================================================
#                             MAIN
# ===================================================================
