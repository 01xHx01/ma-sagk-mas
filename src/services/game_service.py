"""
@File: game_service$.py
@Author: 10045
@Date: 2025/7/25
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
from typing import Dict, Any

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========
from world_model_game_ext import PSROState
from metasolver_plugins import get_metasolver

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================

# ===================================================================
#                             METHOD
# ===================================================================

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class GameService:
    def __init__(self, leader_agent):
        self.leader = leader_agent          # 已持有 up-to-date psro_state

    async def query_best_response(
        self,
        scene_id: str,
        opponent_id: str,
        opponent_sigma: Dict[str, float] | None = None,
        search_budget: int = 4,
    ) -> Dict[str, Any]:
        """
        Return a JSON-serializable action that maximises scalar reward against
        `opponent_sigma` (mixed strategy of *one* opponent) **or** against the
        current global σ if None.
        """
        psro: PSROState = self.leader.psro_state
        if opponent_sigma is None:
            opponent_sigma = psro.sigma.get(opponent_id, None)
            if opponent_sigma is None:
                raise ValueError("Unknown opponent σ")

        # 1) 取最近经验作为候选动作池（Memory top-k + world model stats）
        candidates = (
            self.leader.memory.retrieve_topk(
                context_json={"scene": scene_id, "opponent": opponent_id}, k=search_budget
            )
            or []
        )

        # 2) 若不足预算，调用 OPRO 生成新候选
        if len(candidates) < search_budget:
            opro_solver = get_metasolver("opro", budget=search_budget - len(candidates))
            new_σ = await opro_solver.propose_sigma(psro, self.leader.player_ids)
            candidates.extend(new_σ.get(opponent_id, []))

        # 3) 计算期望收益并挑最优
        best_action, best_reward = None, float("-inf")
        for action in candidates:
            r = await self.leader.simulate_single_step(
                opponent_id=opponent_id,
                opponent_sigma=opponent_sigma,
                self_action=action,
            )
            if r > best_reward:
                best_reward, best_action = r, action
        return {"action": best_action, "expected_reward": best_reward}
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
