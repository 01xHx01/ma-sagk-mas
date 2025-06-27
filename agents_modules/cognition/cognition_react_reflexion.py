# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from typing import Optional
# ========== Internal Application Modules ==========
from agents_modules.cognition.cognition_base import CognitionModule
from agents_modules.memory.memory_base import MemoryModule
from .reflection_pool import SemanticRetriever, ReflectionPool
from .meta_strategy_controller import StrategyMetaControllerV2
from .learning import MultiTierLearningV2

# ===================================================================
#                             CLASS: CognitionModuleV2
# ===================================================================
class CognitionModuleV2(CognitionModule):
    def __init__(
        self,
        agent_id: str = "agent_default",
        task_id: str = "task_default",
        model_name: str = "gpt-4o",
        temperature: float = 0.2,
        memory: Optional[MemoryModule] = None,
        **kwargs
    ):
        memory = memory
        retriever = SemanticRetriever()
        reflections = ReflectionPool()

        reasoners = kwargs.get("reasoner_map") or kwargs.get("reasoner") or {}
        if not reasoners:
            from agents_modules.cognition.reasoning import CoTReasoner
            reasoners = {"cot": CoTReasoner()}

        meta = StrategyMetaControllerV2(
            llm=kwargs.get("llm"),
            reasoner_map={k: type(v) for k, v in reasoners.items()},
        )

        super().__init__(
            #reasoner=reasoners.get("cot") or list(reasoners.values())[0],
            reasoner_map=reasoners,
            learning=MultiTierLearningV2(memory, reflections, retriever),
            memory_module=memory,
            world_model=kwargs.get("world_model"),
            action_system=kwargs.get("action_system"),
            perception_module=kwargs.get("perception_module"),
            planner=kwargs.get("planner"),
            lifecycle=kwargs.get("lifecycle"),
            llm=kwargs.get("llm"),
            llm_name=model_name,
            llm_temperature=temperature,
            profiling_module=kwargs.get("profiling_module"),
        )

        self.agent_id = agent_id
        self.task_id = task_id
        self.meta_strategy = meta
        self.reflection_pool = reflections
        self.semantic_retriever = retriever

    def perceive(self, raw_input: str) -> str:
        events = self.perception(raw_input).get("events", []) if self.perception else raw_input
        if isinstance(events, list):
            return "\n".join([str(e) for e in events])
        return str(events)