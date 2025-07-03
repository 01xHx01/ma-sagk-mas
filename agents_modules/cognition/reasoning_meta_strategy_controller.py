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

STRATEGY_CONFIG_PATH = "reasoning_meta_strategy.json"

# ===================================================================
#                             CLASS: StrategyMetaController
# ===================================================================

class ReasoningStrategyMetaController:
    """
    * Maintain context → reasoner probability map.
    * Support UCB1 exploration + decay.
    * Integrate reflection meta and task-level feedback.
    """
    def __init__(self,
                 llm,
                 reasoner_map: Dict[str, type],
                 cfg_path: str = "reasoning_meta_strategy.json",
                 default_weight: float = 1.0):
        self.llm = llm
        self.reasoner_map = reasoner_map
        self.cfg_path = cfg_path
        self.default_weight = default_weight

        self._load_cfg()
        self._ensure_reasoners()

        self.stats = defaultdict(lambda: {"succ": 0, "fail": 0, "tot": 0, "rew": 0.0})
        self.total_calls = 0
        self.current_context: str = "default"

    def _load_cfg(self):
        if os.path.isfile(self.cfg_path):
            with open(self.cfg_path, "r", encoding="utf-8") as f:
                self.cfg: Dict[str, Dict[str, float]] = json.load(f)
        else:
            self.cfg = {
                "default": {s: self.default_weight for s in self.reasoner_map}
            }
            self._save_cfg()

    def _save_cfg(self):
        with open(self.cfg_path, "w", encoding="utf-8") as f:
            json.dump(self.cfg, f, indent=2, ensure_ascii=False)

    def _ensure_reasoners(self):
        for ctx in self.cfg:
            for s in self.reasoner_map:
                self.cfg[ctx].setdefault(s, self.default_weight)
        self._save_cfg()

    def infer_context(self, observation: str) -> str:
        prompt = (
            "You are a context recognizer for an autonomous agent.\n"
            "Return ONE short lowercase label (use _ instead of spaces) best describing the task.\n"
            f"Observation:\n{observation}\n"
            "Label:"
        )
        try:
            label = self.llm.invoke(prompt).strip().lower().replace(" ", "_")
        except Exception:
            label = "default"

        if label not in self.cfg:
            self.cfg[label] = deepcopy(self.cfg["default"])
            self._save_cfg()

        self.current_context = label
        return label

    def _ucb_score(self, strategy: str) -> float:
        s = self.stats[strategy]
        if s["tot"] == 0:
            return float("inf")
        avg = s["rew"] / s["tot"]
        return avg + math.sqrt(2 * math.log(self.total_calls + 1) / s["tot"])

    def select(self) -> str:
        weights = self.cfg[self.current_context]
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

        best = max(weights.keys(), key=self._ucb_score)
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
            st["rew"] += reward

    def reinforce(self, strategy: str, amount: float = 0.1):
        self.cfg[self.current_context][strategy] += amount
        self._save_cfg()

    def penalize(self, strategy: str, amount: float = 0.1):
        self.cfg[self.current_context][strategy] = max(
            0.01, self.cfg[self.current_context][strategy] - amount
        )
        self._save_cfg()

    def compute_dynamic_reward(self, strategy: str, base: float = 0.1) -> float:
        stats = self.stats[strategy]
        success_rate = (stats["succ"] / stats["tot"]) if stats["tot"] > 0 else 0.5

        if success_rate > 0.7:
            return base * 1.5
        elif success_rate < 0.3:
            return base * 0.5
        else:
            return base

    def compute_dynamic_penalty(self, strategy: str, base: float = 0.1) -> float:
        stats = self.stats[strategy]
        fail_rate = (stats["fail"] / stats["tot"]) if stats["tot"] > 0 else 0.5

        if fail_rate > 0.7:
            return base * 1.5
        elif fail_rate < 0.3:
            return base * 0.5
        else:
            return base

    def decay_weights(self, decay_factor: float = 0.99):
        weights = self.cfg[self.current_context]
        for strategy in weights:
            weights[strategy] *= decay_factor
        self._save_cfg()

    def feedback_from_reflection(
            self,
            strategy: str,
            reflection_meta: Dict[str, Any],
            base_reward: float = 0.1
    ):
        dyn_reward = self.compute_dynamic_reward(strategy, base=base_reward)
        dyn_penalty = self.compute_dynamic_penalty(strategy, base=base_reward)

        self.update_reward(
            strategy,
            dyn_reward
            if reflection_meta.get("success", False) else -dyn_penalty
        )

        suggested = reflection_meta.get("suggested_strategy")
        if suggested and suggested != strategy:
            if suggested not in self.cfg[self.current_context]:
                print(f"[Feedback] Strategy '{suggested}' not found in current context; adding dynamically.")
                self.cfg[self.current_context][suggested] = self.default_weight
                self._save_cfg()
            self.reinforce(suggested, amount=dyn_reward)

        if not reflection_meta.get("success", False):
            self.penalize(strategy, amount=dyn_penalty)

    def compute_task_feedback_score(self, feedback: Dict[str, Any], alpha=1.0, beta=0.5, gamma=0.3, delta=0.2) -> float:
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

    def on_observation(self, observation: str):
        self.infer_context(observation)

    def on_result(self, strategy: str, reward: float):
        self.update_reward(strategy, reward)
        if reward < 0:
            self.penalize(strategy, amount=abs(reward))
        else:
            self.reinforce(strategy, amount=reward)

    def report(self):
        return {"cfg": self.cfg, "stats": dict(self.stats)}
