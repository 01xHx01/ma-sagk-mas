"""
@File: base_strategy_controller$.py
@Author: 10045
@Date: 2025/7/8
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
import os
import random
import time
from collections import defaultdict
from typing import Dict, Any
from copy import deepcopy

# ===================================================================
#                             CLASS: BaseStrategyController
# ===================================================================
class BaseStrategyController:
    """
    Base class for meta_strategy controllers.
    Common logic: config loading, saving, context switching, reward stats, decay, report.
    """

    def __init__(self,
                 agent_map: Dict[str, Any],
                 cfg_path: str,
                 default_weight: float = 1.0):
        self.agent_map = agent_map
        self.cfg_path = cfg_path
        self.default_weight = default_weight

        self._load_cfg()
        self._ensure_agents()

        self.stats = defaultdict(lambda: {
            "succ": 0,
            "fail": 0,
            "tot": 0,
            "rew": 0.0,
            "avg_reward": 0.0,
            "sources": defaultdict(int),
            "last_update": None,
        })
        self.total_calls = 0
        self.current_context: str = "default"

    def _load_cfg(self):
        if os.path.isfile(self.cfg_path):
            with open(self.cfg_path, "r", encoding="utf-8") as f:
                self.cfg: Dict[str, Dict[str, float]] = json.load(f)
        else:
            self.cfg = {
                "default": {name: self.default_weight for name in self.agent_map}
            }
            self._save_cfg()

    def _save_cfg(self):
        os.makedirs(os.path.dirname(self.cfg_path), exist_ok=True)
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            json.dump(self.cfg, f, indent=2, ensure_ascii=False)
        print(f"💾 Strategy config saved to: {self.cfg_path}")

    def _ensure_agents(self):
        for ctx in self.cfg:
            for name in self.agent_map:
                self.cfg[ctx].setdefault(name, self.default_weight)
        self._save_cfg()

    def select_or_create_by_scenario(self, scenario_name: str):
        """
        Select an existing context or create a new one by scenario name.
        """
        if scenario_name in self.cfg:
            self.current_context = scenario_name
            print(f"[Controller] Switched to existing context: {scenario_name}")
        else:
            self.cfg[scenario_name] = deepcopy(self.cfg["default"])
            self._save_cfg()
            self.current_context = scenario_name
            print(f"[Controller] Created new context: {scenario_name} with default weights.")

    def select(self) -> str:
        """
        Select an agent (planner/reasoner) in the current context using weighted random choice.
        """
        weights = self.cfg.get(self.current_context, self.cfg["default"])
        total = sum(weights.values())
        pick = random.random() * total
        cum = 0.0
        for k, w in weights.items():
            cum += w
            if pick <= cum:
                return k
        return list(weights.keys())[0]

    def update_reward(
            self,
            agent: str,
            reward: float,
            source: str = "other",
    ):
        """
        Basic reward statistics update.
        """
        st = self.stats[agent]
        st["tot"] += 1
        self.total_calls += 1
        if reward >= 0:
            st["succ"] += 1
            st["rew"] += reward
        else:
            st["fail"] += 1
            st["rew"] += reward

        st["avg_reward"] = st["rew"] / st["tot"] if st["tot"] else 0
        st["sources"][source] += 1
        st["last_update"] = time.time()

    def reinforce(self, agent: str, amount: float = 0.1):
        self.cfg[self.current_context][agent] += amount
        self._save_cfg()

    def penalize(self, agent: str, amount: float = 0.1):
        self.cfg[self.current_context][agent] = max(
            0.01, self.cfg[self.current_context][agent] - amount
        )
        self._save_cfg()

    def decay_weights(self, decay_factor: float = 0.99):
        """
        Decay all agent weights in the current context.
        """
        weights = self.cfg[self.current_context]
        for agent in weights:
            weights[agent] *= decay_factor
        self._save_cfg()

    def report(self):
        formatted_stats = {}
        for k, v in self.stats.items():
            formatted_sources = dict(v["sources"])
            formatted_stats[k] = {
                "succ": v["succ"],
                "fail": v["fail"],
                "tot": v["tot"],
                "rew": v["rew"],
                "avg_reward": v["avg_reward"],
                "sources": formatted_sources,
                "last_update": v["last_update"],
            }
        return {
            "cfg": self.cfg,
            "stats": formatted_stats,
        }
