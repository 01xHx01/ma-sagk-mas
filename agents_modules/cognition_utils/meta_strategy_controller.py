"""
Meta-strategy controller that learns when to use different DSPy reasoning strategies
(CoT, ToT, CoV, etc.) using a simple memory-based reward mechanism.
"""
from typing import List, Dict, Any
import random
import json

try:
    import dspy
except ImportError:
    dspy = None


class CoTProgram(dspy.Signature):
    prompt: str

class ToTProgram(dspy.Signature):
    prompt: str

class CoVProgram(dspy.Signature):
    prompt: str


class DSPyMetaStrategyController:
    """Simple meta-strategy controller that dynamically selects reasoning strategies."""

    def __init__(self, memory_module=None):
        self.memory = memory_module
        self.available_strategies = {
            "cot": dspy.compile(CoTProgram) if dspy else None,
            "tot": dspy.compile(ToTProgram) if dspy else None,
            "cov": dspy.compile(CoVProgram) if dspy else None,
        }
        # Format: {strategy_name: [success_count, fail_count]}
        self.performance_record: Dict[str, List[int]] = {k: [0, 0] for k in self.available_strategies}

    def choose_strategy(self, observation: str, context: Dict[str, Any]) -> str:
        """Choose a strategy based on meta-learning (weighted sampling)."""
        weights = []
        for k, (succ, fail) in self.performance_record.items():
            score = succ / (succ + fail + 1e-5)
            weights.append(score)
        strategy = random.choices(list(self.available_strategies.keys()), weights=weights)[0]
        return strategy

    def get_program(self, strategy_name: str):
        return self.available_strategies[strategy_name]

    def update_performance(self, strategy_name: str, success: bool):
        if strategy_name not in self.performance_record:
            return
        if success:
            self.performance_record[strategy_name][0] += 1
        else:
            self.performance_record[strategy_name][1] += 1

    def log_result(self, observation: str, strategy: str, success: bool, trace: str = ""):
        if self.memory:
            self.memory.write_event({
                "type": "meta_strategy_feedback",
                "observation": observation,
                "strategy": strategy,
                "success": success,
                "trace": trace,
            })

    def record_reflection(self, error_trace: Dict[str, Any]):
        """Optional: handle global reflection data (e.g. failed cases)"""
        # e.g., adjust weights or blacklist prompts
        pass

import random
from typing import Dict, Any, List

class MetaStrategyController:
    """Dynamically assign weights based on psychological state + context."""
    def __init__(self, strategies: List[str] = None):
        self._stats = {s: {"success": 1, "fail": 1} for s in (strategies or ["cot", "tot", "react_reflex"])}
    # ---- Core API ----
    def choose(self, mental_state: Dict[str, Any], context: Dict[str, Any]) -> str:
        weights = {s: v["success"]/(v["success"]+v["fail"]) for s,v in self._stats.items()}
        total = sum(weights.values())
        pick = random.random() * total
        cum = 0
        for s,w in weights.items():
            cum += w
            if pick <= cum: return s
        return "cot"
    def update(self, strategy: str, success: bool):
        if success: self._stats[strategy]["success"] += 1
        else:       self._stats[strategy]["fail"] += 1