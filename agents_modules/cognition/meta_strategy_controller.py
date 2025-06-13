"""
Meta-strategy controller that learns when to use different DSPy reasoning strategies
(CoT, ToT, CoV, etc.) using a simple memory-based reward mechanism.

V1 examples:
context = agent.meta_controller.infer_context(agent.llm, observation)
agent.current_strategy = agent.meta_controller.select(list(agent.reasoner_map.keys()), context)
agent.reasoner = agent.reasoner_map[agent.current_strategy]()

V2 examples:
meta = StrategyMetaController(
    llm=agent.llm,
    reasoner_map=agent.reasoner_map,
    cfg_path="meta_strategy.json"
)
agent.meta_controller = meta

meta.on_observation(obs)
strat = meta.select()
agent.current_strategy = strat
agent.reasoner = agent.reasoner_map[strat]()
...
meta.on_result(strat, reward=result.get("reward", -1))
"""
import json
import os
import math
import random
from collections import defaultdict
from typing import Optional, Dict, List
from copy import deepcopy

STRATEGY_CONFIG_PATH = "meta_strategy.json"

class StrategyMetaControllerV1:
    def __init__(self, strategy_list: Optional[List[str]] = None):
        self.strategy_stats = defaultdict(lambda: {"success": 0,
                                                   "fail": 0,
                                                   "total": 0,
                                                   "reward_sum": 0.0})
        self.total_calls = 0

        # Load or initialize config
        if os.path.exists(STRATEGY_CONFIG_PATH):
            with open(STRATEGY_CONFIG_PATH, "r") as f:
                self.meta_strategy_config = json.load(f)
        else:
            self.meta_strategy_config = {"default": {s: 1.0 for s in strategy_list or []}}
            self._save_config()

        if strategy_list:
            self._sync_strategies(strategy_list)

    def _save_config(self):
        with open(STRATEGY_CONFIG_PATH, "w") as f:
            json.dump(self.meta_strategy_config, f, indent=2)

    def _sync_strategies(self, all_strategies: List[str]):
        for context in self.meta_strategy_config:
            for s in all_strategies:
                if s not in self.meta_strategy_config[context]:
                    self.meta_strategy_config[context][s] = 1.0
        self._save_config()

    def update(self, strategy: str, reward: float):
        stats = self.strategy_stats[strategy]
        stats["total"] += 1
        if reward >= 0:
            stats["success"] += 1
        else:
            stats["fail"] += 1
        stats["reward_sum"] += reward
        self.total_calls += 1

    def ucb1(self, strategy: str) -> float:
        stats = self.strategy_stats[strategy]
        n = stats["total"]
        if n == 0:
            return float("inf")
        avg = stats["reward_sum"] / n
        return avg + math.sqrt(2 * math.log(self.total_calls + 1) / n)

    def select(self, candidates: list[str], context: Optional[str] = None) -> str:
        context = context or "default"
        weights = self.meta_strategy_config.get(context)

        if not weights:
            weights = self.meta_strategy_config["default"]
            self.meta_strategy_config[context] = weights
            self._save_config()

        weighted = [(s, weights.get(s, 1.0)) for s in candidates]
        total = sum(w for _, w in weighted)
        probs = [(s, w / total) for s, w in weighted]
        chosen = random.choices([s for s, _ in probs], weights=[p for _, p in probs])[0]
        return chosen

    def penalize(self, strategy: str, context: Optional[str] = None, weight: float = 0.1):
        stats = self.strategy_stats[strategy]
        stats["reward_sum"] -= weight
        stats["fail"] += 1
        stats["total"] += 1
        self.total_calls += 1

        context = context or "default"
        if context in self.meta_strategy_config and strategy in self.meta_strategy_config[context]:
            self.meta_strategy_config[context][strategy] = max(
                0.01, self.meta_strategy_config[context][strategy] - weight
            )
            self._save_config()

    def reinforce(self, strategy: str, context: Optional[str] = None, weight: float = 0.1):
        stats = self.strategy_stats[strategy]
        stats["reward_sum"] += weight
        stats["success"] += 1
        stats["total"] += 1
        self.total_calls += 1

        context = context or "default"
        if context in self.meta_strategy_config and strategy in self.meta_strategy_config[context]:
            self.meta_strategy_config[context][strategy] += weight
            self._save_config()

    def infer_context(self, llm, observation: str) -> str:
        prompt = (
            "You are a context recognizer for an autonomous agent.\n"
            "Given an observation, return a short context label (e.g., 'math', 'web_search', 'debug').\n"
            f"Observation: {observation}\nContext:"
        )
        context = llm.predict(prompt).strip().lower().replace(" ", "_")
        if context not in self.meta_strategy_config:
            self.meta_strategy_config[context] = dict(self.meta_strategy_config.get("default", {}))
            self._save_config()
        return context

    def report(self) -> Dict[str, Dict[str, float]]:
        return {k: dict(v) for k, v in self.strategy_stats.items()}

class StrategyMetaControllerV2:
    """
    * Maintain the JSON configuration file of "Scenario → Meta-Strategy Weight Distribution"
    * LLM selects the most appropriate scenario (profile) based on observation at runtime
    * Copy the default distribution and write it to the file when no scenario is matched
    * Refresh the JSON weight in real time when punishing/strengthening the strategy
    * Automatically fill in the default weight = 1.0 for all profiles when adding a reasoner
    """
    def __init__(self,
                 llm,                              # embedded LLM
                 reasoner_map: Dict[str, type],    # from CognitionModule
                 cfg_path: str = "meta_strategy.json",
                 default_weight: float = 1.0):
        self.llm = llm
        self.reasoner_map = reasoner_map
        self.cfg_path = cfg_path
        self.default_weight = default_weight

        self._load_cfg()
        self._ensure_reasoners()

        # runtime stats for UCB1 exploration
        self.stats = defaultdict(lambda: {"succ": 0, "fail": 0, "tot": 0, "rew": 0.0})
        self.total_calls = 0

        self.current_context: str = "default"

    # ------------------------------------------------------------------ #
    #                       Config IO & helpers                       
    # ------------------------------------------------------------------ #
    def _load_cfg(self):
        if os.path.isfile(self.cfg_path):
            with open(self.cfg_path, "r", encoding="utf-8") as f:
                self.cfg: Dict[str, Dict[str, float]] = json.load(f)
        else:
            # build default profile with all strategies weight=1
            self.cfg = {
                "default": {s: self.default_weight for s in self.reasoner_map}
            }
            self._save_cfg()

    def _save_cfg(self):
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            json.dump(self.cfg, f, indent=2, ensure_ascii=False)

    def _ensure_reasoners(self):
        """Make sure each profile contains all reasoner keys"""
        for ctx in self.cfg:
            for s in self.reasoner_map:
                self.cfg[ctx].setdefault(s, self.default_weight)
        self._save_cfg()

    # ------------------------------------------------------------------ #
    #                       LLM-based profile selection                       
    # ------------------------------------------------------------------ #
    def infer_context(self, observation: str) -> str:
        """Use LLM to map observation → short context label."""
        prompt = (
            "You are a context recognizer for an autonomous agent.\n"
            "Return ONE short lowercase label (use _ instead of spaces) best describing the task.\n"
            f"Observation:\n{observation}\n"
            "Label:"
        )
        try:
            label = self.llm.predict(prompt).strip().lower().replace(" ", "_")
        except Exception:
            label = "default"

        if label not in self.cfg:
            # new context → copy default weights
            self.cfg[label] = deepcopy(self.cfg["default"])
            self._save_cfg()

        self.current_context = label
        return label

    # ------------------------------------------------------------------ #
    #                        Strategy selection & update                       
    # ------------------------------------------------------------------ #
    def _ucb_score(self, strategy: str) -> float:
        s = self.stats[strategy]
        if s["tot"] == 0:
            return float("inf")
        avg = s["rew"] / s["tot"]
        return avg + math.sqrt(2 * math.log(self.total_calls + 1) / s["tot"])

    def select(self) -> str:
        """Select strategy under current_context with weight + UCB exploration."""
        weights = self.cfg[self.current_context]
        # ① sample by weight
        total_w = sum(weights.values())
        pick = random.random() * total_w
        cum = 0.0
        base_choice = None
        for k, w in weights.items():
            cum += w
            if pick <= cum:
                base_choice = k
                break
        base_choice = base_choice or list(weights.keys())[0]

        # ② exploration using UCB1 between candidate & others (simple)
        best = max(weights.keys(), key=self._ucb_score)
        # 20% chance explore
        chosen = best if random.random() < 0.2 else base_choice
        return chosen

    def update_reward(self, strategy: str, reward: float):
        st = self.stats[strategy]
        st["tot"] += 1
        self.total_calls += 1
        if reward >= 0:
            st["succ"] += 1
            st["rew"] += reward
        else:
            st["fail"] += 1
            st["rew"] += reward  # reward negative

    def reinforce(self, strategy: str, amount: float = 0.1):
        self.cfg[self.current_context][strategy] += amount
        self._save_cfg()

    def penalize(self, strategy: str, amount: float = 0.1):
        self.cfg[self.current_context][strategy] = max(
            0.01, self.cfg[self.current_context][strategy] - amount
        )
        self._save_cfg()

    # ------------------------------------------------------------------ #
    #                       Public API used by agent / learning                       
    # ------------------------------------------------------------------ #
    def on_observation(self, observation: str):
        """Call this at the start of a cycle to set current_profile."""
        self.infer_context(observation)

    def on_result(self, strategy: str, reward: float):
        """Learning hook — positive reward reinforces, negative penalizes."""
        self.update_reward(strategy, reward)
        if reward < 0:
            self.penalize(strategy, amount=abs(reward))
        else:
            self.reinforce(strategy, amount=reward)

    def report(self):  # for debugging
        return {"cfg": self.cfg, "stats": dict(self.stats)}

# ===================================================================
# ...
# ===================================================================

# ========== ... ==========

    # ------------------------------------------------------------------ #
    #                       ...                       
    # ------------------------------------------------------------------ #
    
    # ---- ... ----  