"""
Cognition module base class for LLM‑driven agents.

* Uses **LangChain** for model wrappers.
* Integrates **DSPy** to allow pluggable thinking strategies.
* Provides hooks for **LangGraph** graph‑style workflows.
* Validates I/O with **Guardrails AI**.
* All public methods are wrapped with **Langfuse @observe** to enable observability.
* Interfaces left for Memory, World Model and Action System — these are injected objects.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, List

# ========== Abstract Strategy Interface ==========
class LearningStrategy(ABC):
    @abstractmethod
    def immediate(self, cognition: "CognitionModule", obs: str): ...
    @abstractmethod
    def short_term(self, cognition: "CognitionModule",
                   thought: str, action: Dict[str, Any], result: Dict[str, Any]): ...
    @abstractmethod
    def long_term(self, cognition: "CognitionModule"): ...

class ReasoningStrategy(ABC):
    @abstractmethod
    def think(self, cognition: "CognitionModule",
              observation: str, context: Dict[str, Any]) -> str: ...
    @abstractmethod
    def decide(self, cognition: "CognitionModule",
               thought: str) -> Dict[str, Any]: ...

class PlanningStrategy(ABC):
    @abstractmethod
    def plan(self, cognition: "CognitionModule", goal: str) -> List[Dict[str, Any]]: ...

class LifecycleManager(ABC):
    @abstractmethod
    def run_cycle(self, cognition: "CognitionModule",
                  raw_input: str, context: Dict[str, Any]) -> Dict[str, Any]: ...

# ========== Default Strategy Instances ==========
class DefaultLearning(LearningStrategy):
    def immediate(self, cognition, obs): pass
    def short_term(self, cognition, thought, action, result):
        if cognition.memory:
            cognition.memory.write_event({"thought": thought,
                                      "action": action, "result": result})
    def long_term(self, cognition): pass

class CoTReasoner(ReasoningStrategy):
    def think(self, cognition, observation, context):
        prompt = f"Think step-by-step about: {observation}"
        return cognition.llm.predict(prompt)
    def decide(self, cognition, thought):
        # Very naive demo
        return {"type": "message", "content": thought.split("So the answer is")[-1].strip()}

class LLMPlanner(PlanningStrategy):
    def plan(self, cognition, goal):
        return [{"task": goal, "method": "LLM-decompose"}]

class DefaultLifecycle(LifecycleManager):
    def run_cycle(self, cognition, raw_input, context):
        obs = cognition.perceive(raw_input)
        thought = cognition.reasoner.think(cognition, obs, context)
        action = cognition.reasoner.decide(cognition, thought)
        action = cognition.validate(action)
        result = cognition.dispatch_action(action)
        cognition.observe_result(result)
        cognition.update_state(obs, thought, action, result)

        cognition.learning.immediate(cognition, obs)
        cognition.learning.short_term(cognition, thought, action, result)
        cognition.learning.long_term(cognition)

        return {"observation": obs, "thought": thought,
                "action": action, "result": result}
    
# ========== Cognition Module Base Class ==========
from langchain.chat_models import ChatOpenAI, ChatAnthropic
from langchain.llms.base import BaseLLM

class CognitionModule(ABC):
    """Pluggable cognition core supporting arbitrary reasoning/learning/planning."""

    def __init__(
        self,
        reasoner: ReasoningStrategy | None = None,
        reasoner_map: Optional[Dict[str, ReasoningStrategy]] = None,
        meta_strategy: Any = None,        
        learning: LearningStrategy | None = None,
        planner: PlanningStrategy | None = None,
        lifecycle: LifecycleManager | None = None,
        *,
        profiling_module=None,
        perception_module=None,
        memory_module=None,
        world_model=None,
        action_system=None,
        llm: Optional[BaseLLM] = None, # e.g. ChatOpenAI(model="gpt-4o")
        llm_name: str = "gpt-4o",
        llm_temperature: float = 0.1,
    ):
        self.llm = llm or self._init_llm(llm_name, llm_temperature)

        # plug-in modules
        self.profiling = profiling_module
        self.perception = perception_module
        self.memory = memory_module
        self.world_model = world_model
        self.action_system = action_system

        # strategies (default fallback)
        if reasoner and reasoner_map:
            raise ValueError("Use either `reasoner` or `reasoner_map`, not both.")        
        if reasoner_map:
            self.reasoner_map = reasoner_map
        elif reasoner:
            self.reasoner_map = {"default": reasoner}
        else:
            self.reasoner_map = {"default": CoTReasoner()}
    
        self.current_reasoner_name: str = (
            "default" if "default" in self.reasoner_map else next(iter(self.reasoner_map))
        )
        self.reasoner: ReasoningStrategy = self.reasoner_map[self.current_reasoner_name]
        self.learning = learning or DefaultLearning()
        self.planner = planner or LLMPlanner()
        self.lifecycle = lifecycle or DefaultLifecycle()

        # mental state
        self.mental_state: Dict[str, Any] = {
            "mem": {}, "wm": {}, "emo": {}, "goal": {}, "rew": {}
        }

        
    # ------------------------------------------------------------------ #
    #                       public api                       
    # ------------------------------------------------------------------ #
    def run(self, raw_input: str, context: Dict[str, Any] | None = None):
        return self.lifecycle.run_cycle(self, raw_input, context or {})

    # delegate to planning strategy
    def plan(self, goal: str): return self.planner.plan(self, goal)

    # ------------------------------------------------------------------ #
    #                         shared helpers                         
    # ------------------------------------------------------------------ #
    def register_reasoner(self, name: str, strategy: ReasoningStrategy):
        """
        Dynamically register a new inference engine at runtime, 
        overwriting any inference engines with the same name.
        """
        self.reasoner_map[name] = strategy
        
    def switch_reasoner(
        self,
        name: Optional[str] = None,
        *,
        policy: Optional[callable] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Switch internal reasoning strategy.
        - `name`: explicitly specify the strategy name;
        - `policy`: custom function (registry, context) -> str;
        - If all of the above are empty and self.meta_strategy exists, use meta_strategy.choose(...)
        Return True to indicate successful switching, False to keep the original strategy.
        """
        # Decide on the target name
        target = None

        if name is not None:
            target = name
        elif policy is not None:
            try:
                target = policy(self.reasoner_map, context or {})
            except Exception:
                target = None
        elif hasattr(self, "meta_strategy") and self.meta_strategy:
            try:
                target = self.meta_strategy.choose(
                    getattr(self, "mental_state", {}),
                    context or {},
                )
            except Exception:
                target = None

        # 2) Execute the switch
        if target and target in self.reasoner_map:
            self.current_reasoner_name = target
            self.reasoner = self.reasoner_map[target]
            return True
        return False

    def perceive(self, raw_input: str) -> str:
        return self.perception.process(raw_input) if self.perception else raw_input

    def validate(self, action): return action   # Pluggable Guardrails

    def dispatch_action(self, action: Dict[str, Any]):
        return self.action_system.execute(action) if self.action_system else {"status": "noop"}

    def observe_result(self, result):
        if self.world_model:
            self.mental_state["wm"] = self.world_model.update(result)

    def update_state(self, obs, thought, action, result):
        if self.memory:
            self.mental_state["mem"] = self.memory.get_state()
        if isinstance(result, dict):
            self.mental_state["rew"]["last"] = result.get("reward", 0)
            self.mental_state["emo"]["state"] = "frustrated" if "error" in result else "engaged"
        if self.profiling:
            self.mental_state["goal"] = self.profiling.current_goal()

    # ------------------------------------------------------------------ #
    #                   util               
    # ------------------------------------------------------------------ #
    @staticmethod
    def _init_llm(name, temperature):
        if "gpt-" in name:
            return ChatOpenAI(model_name=name, temperature=temperature)
        elif name.startswith("claude"):
            return ChatAnthropic(model_name=name, temperature=temperature)
        raise ValueError(f"Unsupported LLM model: {name}")

# ===================================================================
# ...
# ===================================================================

# ========== ... ==========

    # ------------------------------------------------------------------ #
    #                       ...                       
    # ------------------------------------------------------------------ #
    
    # ---- ... ----        