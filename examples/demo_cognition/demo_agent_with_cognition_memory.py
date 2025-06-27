# -*- coding: utf-8 -*-
"""
@File: demo_agent_with_cognition_memory.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""


# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from langchain_openai import ChatOpenAI

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========
from agents_modules.profiling import Profile, BasicInfo, PsychTraits, CooperationStyle, RiskTolerance, CommunicationStyle
from agents_modules.perception import PerceptionModule
from agents_modules.memory.memory_base import MemoryModule
from agents_modules.cognition.reflection_pool import ReflectionPool, SemanticRetriever
from agents_modules.cognition.meta_strategy_controller import StrategyMetaControllerV2
from agents_modules.cognition.lifecycle import ReActReflexionLifecycle
from agents_modules.cognition.reasoning import CoTReasoner
from agents_modules.cognition.cognition_base import CognitionModule
from agents_modules.cognition.learning import MultiTierLearningV2
from agents_modules.cognition.planning import GraphPlanner
from agents_modules.world_model.world_model_base import WorldModelBase
from agents_modules.action_system import ActionSystem

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
profile = Profile(
    basic=BasicInfo(
        name="agent_001",
        role="task_solver",
        capabilities=["reasoning", "planning", "action execution"],
        description="An intelligent agent that solves tasks autonomously."
    ),
    psych=PsychTraits(
        cooperation=CooperationStyle.COOPERATIVE,
        risk_tolerance=RiskTolerance.MEDIUM,
        exploration_rate=0.5,
        communication=CommunicationStyle.CONCISE
    )
)

perception = PerceptionModule(
    model_name="gpt-4o",
    schema_config_path="perception_schema_config.json"
)

memory = MemoryModule("agent_001")
reflections = ReflectionPool()
retriever = SemanticRetriever()

reasoners = {
    "cot": CoTReasoner,
}

meta_strategy = StrategyMetaControllerV2(
    llm=ChatOpenAI(model_name="gpt-4o"),
    reasoner_map=reasoners
)

class CognitionModuleV2(CognitionModule):
    def __init__(self,
                 agent_id: str,
                 task_id: str,
                 profile: Profile,
                 reasoner,
                 memory_module,
                 perception_module,
                 meta_strategy,
                 reflections,
                 retriever,
                 planner,
                 lifecycle,
                 llm):

        super().__init__(
            reasoner=reasoner,
            learning=MultiTierLearningV2(memory_module, reflections, retriever),
            planner=planner,
            lifecycle=lifecycle,
            perception_module=perception_module,
            memory_module=memory_module,
            world_model=WorldModelBase(),
            action_system=ActionSystem(),
            llm=llm
        )
        self.agent_id = agent_id
        self.task_id = task_id
        self.profile = profile
        self.reflection_pool = reflections
        self.meta_strategy = meta_strategy
        self.current_reasoner_name = "cot"
        self.reasoner_map = reasoners

    def perceive(self, raw_input: str) -> str:
        events = self.perception(raw_input).get("events", [])
        return str(events)

planner_instance = GraphPlanner(llm=ChatOpenAI(model_name="gpt-4o"))

agent_v2 = CognitionModuleV2(
    agent_id="agent_001",
    task_id="task_20250623_01",
    profile=profile,
    reasoner=reasoners["cot"](),
    memory_module=memory,
    perception_module=perception,
    meta_strategy=meta_strategy,
    reflections=reflections,
    retriever=retriever,
    planner=planner_instance,
    lifecycle=ReActReflexionLifecycle(max_retries=1),
    llm=ChatOpenAI(model_name="gpt-4o")
)

# ===================================================================
#                             MAIN
# ===================================================================
if __name__ == "__main__":
    # raw user input
    raw_input = "The conveyor belt in section B3 just stopped unexpectedly."

    result = agent_v2.lifecycle.run_cycle(
        cognition=agent_v2,
        raw_input=raw_input,
        context={}
    )

    print("\n=== Cycle Result ===")
    for k, v in result.items():
        print(f"{k}: {v}")