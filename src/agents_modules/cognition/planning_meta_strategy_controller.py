"""
@File: planning_meta_strategy_controller$.py
@Author: 10045
@Date: 2025/7/2
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import os
import logging
from typing import Dict, Any

# ========== Internal Application Modules ==========
from .base_strategy_controller import BaseStrategyController
from config import BASE_DIR

STRATEGY_CONFIG_PATH = str(BASE_DIR/ "src" /"meta_strategy" /"planning_meta_strategy.json")
logger = logging.getLogger(__name__)
# ===================================================================
#                             CLASS: PlanningStrategyController
# ===================================================================
class PlanningStrategyController(BaseStrategyController):
    """
    Controller for planning strategies.
    Uses simple, stable reward-based updates.
    """

    def __init__(self,
                 planners: Dict[str, Any],
                 cfg_path: str = STRATEGY_CONFIG_PATH,
                 default_weight: float = 1.0):
        super().__init__(planners, cfg_path, default_weight)
        logger.info(f"[PlanningStrategyController] Initialized with planners: {list(planners.keys())}")

    def update_planner(self, planner: str, reward: float):
        """
        Update planner statistics and apply stable small-step reinforcement or penalization.
        """
        logger.info(f"[PlanningStrategyController] Updating planner '{planner}' with reward: {reward}")

        self.update_reward(planner, reward)

        step_size = 0.05
        if reward >= 0:
            logger.debug(f"[PlanningStrategyController] Reinforcing planner '{planner}' by {step_size}")
            self.reinforce(planner, amount=step_size)
        else:
            logger.debug(f"[PlanningStrategyController] Penalizing planner '{planner}' by {step_size}")
            self.penalize(planner, amount=step_size)

        logger.debug("[PlanningStrategyController] Decaying all planner weights (factor 0.99) to avoid dominance")
        self.decay_weights(decay_factor=0.99)

        logger.info(f"[PlanningStrategyController] Update complete for planner '{planner}'")

    def select_planner(self):
        """Alias for `select()` kept for backward compatibility."""
        selected = self.select()
        logger.info(f"[PlanningStrategyController] Selected planner: {selected}")
        return selected