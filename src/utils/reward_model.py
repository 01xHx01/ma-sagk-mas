"""
@File: reward_model$.py
@Author: 10045
@Date: 2025/7/31
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations

import logging
import numpy as np
from dataclasses import dataclass
from typing import Dict, Sequence

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
KPI_NAMES = (
    "profit",
    "service_level",
    "inventory_turnover",
    "energy_efficiency",
    "risk_exposure",
    "trust_compliance",
)
_RISK_IDX   = KPI_NAMES.index("risk_exposure")
_TRUST_IDX  = KPI_NAMES.index("trust_compliance")
M = len(KPI_NAMES)

W0 = np.array([0.40, 0.25, 0.10, 0.10, 0.10, 0.05])

@dataclass
class ProfileWeights:
    risk_aversion: float = 0.0   # λ_i ∈ [0,1]
    untrustworthy: float = 0.0   # τ_i ∈ [0,1]

    def vector(self) -> np.ndarray:
        """Eq (9): weight adjustment & renorm"""
        w = W0.copy()
        w[_RISK_IDX]  *= 1 - self.risk_aversion
        w[_TRUST_IDX] *= 1 - self.untrustworthy
        w = w / w.sum()
        return w

# ===================================================================
#                             METHOD
# ===================================================================
def scalar_utility(kpi_vec: Sequence[float], weights: np.ndarray) -> float:
    """u_i = wᵀ k — dim alignment is guaranteed externally"""
    return float(np.dot(weights, np.asarray(kpi_vec)))

def make_reward_fn(
    player_profiles: Dict[str, ProfileWeights]
):
    """
    Return closure reward(joint_kpi_vec) -> {pid: scalar}
    joint_kpi_vec : Dict[player_id | 'env', kpi_tuple]
    """
    weight_cache = {pid: prof.vector() for pid, prof in player_profiles.items()}

    def _reward(joint_kpis: Dict[str, Sequence[float]]) -> Dict[str, float]:
        return {
            pid: scalar_utility(kpis, weight_cache[pid])
            for pid, kpis in joint_kpis.items()
        }

    return _reward
