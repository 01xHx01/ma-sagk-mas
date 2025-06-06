import json
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional

# ---- Internal Dependencies ----
from . import reasoning
from .memory import MemoryModule
from .reflection_pool import ReflectionPool, SemanticRetriever

# ========== Reflection Data Structure ==========
@dataclass
class Reflection:
    """Unify JSON reflection objects."""
    level: str          # low | mid | high
    task_type: str
    fail_root: str
    suggestion: str

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def low(action, result) -> "Reflection":
        return Reflection(
            level="low",
            task_type=str(action.get("type", "generic")),
            fail_root=str(result.get("error", "unknown")),
            suggestion=f"Next time avoid `{action}` because {result.get('error')}.",
        )

# ========== Learning main class ==========    
class MultiTierLearning:
    """Multi-scale learning: immediate / short-term / long-term"""
    def __init__(self, 
                 memory: MemoryModule, 
                 reflections: ReflectionPool,
                 retriever: SemanticRetriever,
                 filter_fn: Optional[callable] = None,
                 ):
        self.memory = memory
        self.reflections = reflections
        self.reflection_retriever = retriever
        
    # ------------------------------------------------------------------ #
    #                       Immediate Learning                       
    # ------------------------------------------------------------------ #
    def immediate(self, agent, obs: str):
        """
        Can be used for few-shot prompt creation/recent case retrieval initialization.
        """
        if hasattr(agent.reasoner, "recent_examples"):
            agent.reasoner.recent_examples.append(obs)

        self.memory.write_event({
            "type": "observation",
            "content": obs,
            "meta": {"phase": "immediate"}
        })
    # ------------------------------------------------------------------ #
    #                       Short-Term Learning                       
    # ------------------------------------------------------------------ #
    def short_term(self, agent, thought: str, action: Dict[str, Any], result: Dict[str, Any]):
        """
        The reflection mechanism is triggered when writing to STM+ fails.
        """
        # Writing inference records
        self.memory.write_event({
            "type": "thought",
            "thought": thought,
            "action": action,
            "result": result,
        })

        # Check for errors, add reflections (reflections should clearly state what was reflected on/what failed/what was attempted to fix)
        if "error" in result:
            reflection = {
                "level": "action",
                "content": f"Action `{action}` failed: {result['error']}",
                "meta": {
                    "reasoner": getattr(agent, "current_reasoner_name", None),
                    "task": agent.mental_state.get("goal", "unknown")
                }
            }
            self.reflections.add(**reflection)
            self.memory.write_event({"type": "reflection", **reflection})
    # ------------------------------------------------------------------ #
    #                       Long-Term Learning                       
    # ------------------------------------------------------------------ #
    def long_term(self, agent):
        """
        Perform derivation after every N events: extract knowledge from the episodic (e.g., behavior patterns, summaries, triples)
        """
        episodic = self.memory.episodic.buffer
        semantic = self.memory.semantic

        if len(episodic) > 0 and len(episodic) % 50 == 0:
            # TODO: Replace with actual derivation logic (e.g. triplet extraction, summary)
            summary = self._derive_semantic_summary(episodic)
            semantic.write("summary_" + str(len(semantic.buffer)), summary)

    # --- Internal Helper ---
    def _derive_semantic_summary(self, episodes: list) -> str:
        """
        Temporarily use text aggregation method, and KG Builder / DSL template generation can be connected in the future
        """
        summaries = []
        for e in episodes[-10:]:
            if isinstance(e, dict):
                thought = e.get("thought", "")
                result = e.get("result", {})
                summaries.append(f"Thought: {thought} => Result: {result}")
        return "\n".join(summaries) or "No significant semantic info."
    # ------------------------------------------------------------------ #
    #                       ...                       
    # ------------------------------------------------------------------ #
# ========== More ==========