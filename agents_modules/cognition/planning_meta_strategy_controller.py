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
import json
import os
import math
import random
from collections import defaultdict
from typing import Dict, Any
from copy import deepcopy

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class PlanningStrategyController:
    """
    Manage context → planner probability map.
    Support dynamic feedback updates and decay.
    """
    def __init__(
            self,
            planners: Dict[str, Any],
            cfg_path: str = "planning_meta_strategy.json",
            default_weight: float = 1.0
    ):
        self.planners = planners
        self.cfg_path = cfg_path
        self.default_weight = default_weight

        self._load_cfg()
        self._ensure_planners()

        self.stats = defaultdict(lambda: {"succ": 0, "fail": 0, "tot": 0, "rew": 0.0})
        self.total_calls = 0
        self.current_context: str = "default"

    def _load_cfg(self):
        if os.path.isfile(self.cfg_path):
            with open(self.cfg_path, "r", encoding="utf-8") as f:
                self.cfg: Dict[str, Dict[str, float]] = json.load(f)
        else:
            self.cfg = {
                "default": {name: self.default_weight for name in self.planners}
            }
            self._save_cfg()

    def _save_cfg(self):
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            json.dump(self.cfg, f, indent=2, ensure_ascii=False)

    def _ensure_planners(self):
        for ctx in self.cfg:
            for name in self.planners:
                self.cfg[ctx].setdefault(name, self.default_weight)
        self._save_cfg()

    def select_planner(self, context: str) -> str:
        weights = self.cfg.get(context, self.cfg["default"])
        total = sum(weights.values())
        pick = random.random() * total
        cum = 0.0
        for k, w in weights.items():
            cum += w
            if pick <= cum:
                return k
        return list(weights.keys())[0]

    def update_reward(self, planner: str, reward: float):
        st = self.stats[planner]
        st["tot"] += 1
        self.total_calls += 1
        if reward >= 0:
            st["succ"] += 1
            st["rew"] += reward
        else:
            st["fail"] += 1
            st["rew"] += reward

    def reinforce(self, planner: str, amount: float = 0.1):
        self.cfg[self.current_context][planner] += amount
        self._save_cfg()

    def penalize(self, planner: str, amount: float = 0.1):
        self.cfg[self.current_context][planner] = max(0.01, self.cfg[self.current_context][planner] - amount)
        self._save_cfg()

    def compute_task_feedback_score(
            self,
            feedback: Dict[str, Any],
            alpha=1.0,
            beta=0.5,
            gamma=0.3,
            delta=0.2
    ) -> float:
        success_reward = 1.0 if feedback.get("success", False) else -1.0
        time_penalty = min(feedback.get("completion_time", 60) / 60.0, 1.0)
        error_penalty = min(feedback.get("errors", 1) / 5.0, 1.0)
        productivity_bonus = feedback.get("productivity_score", 0.5)

        score = (
            alpha * success_reward
            - beta * time_penalty
            - gamma * error_penalty
            + delta * productivity_bonus
        )
        return score

    def decay_weights(self, decay_factor: float = 0.99):
        weights = self.cfg[self.current_context]
        for planner in weights:
            weights[planner] *= decay_factor
        self._save_cfg()

    def report(self):
        return {"cfg": self.cfg, "stats": dict(self.stats)}

