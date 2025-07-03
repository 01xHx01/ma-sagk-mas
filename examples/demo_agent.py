"""
@File: demo_agent$.py
@Author: 10045
@Date: 2025/7/3
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========

# ========== Third-Party Packages ==========
from langchain_openai import ChatOpenAI

# ========== Internal Application Modules ==========
from agents_modules.profiling import Profile, BasicInfo, PsychTraits, CooperationStyle, RiskTolerance, CommunicationStyle
from agents_modules.perception.perception import PerceptionModule
from agents_modules.memory.memory_base import MemoryModule
from agents_modules.cognition.cognition_base import CognitionBase
from agents_modules.world_model.world_model_base import WorldModelBase
from agents_modules.action_system.action_system_base import ActionSystem
from agents_modules.memory.memory_item import MemoryItem
from agents.general_agent import AgentBase

# ===================================================================
#                        PROFILE CONFIGURATION
# ===================================================================
basic_info = BasicInfo(
    name="IndusAgent",
    role="line_maintenance_operator",
    capabilities=["adjust_speed", "calibrate_motor"],
    description="Agent specializing in reducing downtime and maintaining Line 3 stability."
)

psych_traits = PsychTraits(
    cooperation=CooperationStyle.COOPERATIVE,
    risk_tolerance=RiskTolerance.MEDIUM,
    exploration_rate=0.5,
    communication=CommunicationStyle.CONCISE
)

profile = Profile(basic=basic_info, psych=psych_traits)

# ===================================================================
#                          MODULE INITIALIZATION
# ===================================================================
perception = PerceptionModule(name="indus_perception", launch_gui=False)
memory = MemoryModule(agent_id=basic_info.name)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
cognition = CognitionBase(llm=llm, profile=profile)

# Mock environment layout
ENVIRONMENT_LAYOUT = {"lines": ["Line 1", "Line 2", "Line 3"]}

world_model = WorldModelBase(profile, llm, ENVIRONMENT_LAYOUT)

# Mock action system
def adjust_speed(**kwargs):
    print("⚙️ [Action] Adjusting speed with params:", kwargs)
    return f"Speed adjusted: {kwargs}"

def calibrate_motor(**kwargs):
    print("⚙️ [Action] Calibrating motor with params:", kwargs)
    return f"Motor calibrated: {kwargs}"

action_registry = {
    "adjust_speed": adjust_speed,
    "calibrate_motor": calibrate_motor
}

action_sys = ActionSystem(toolkit={}, action_registry=action_registry)

# ===================================================================
#                              AGENT BASE
# ===================================================================
agent = AgentBase(
    profile,
    perception,
    memory,
    cognition,
    world_model,
    action_sys
)
graph = agent.build_graph()

# ===================================================================
#                                INPUT
# ===================================================================
demo_input = {
    "input": "Line 3 reports vibration spike at 12 mm/s (normal < 8 mm/s), current downtime is 20%. Immediate action required.",
    "stop": False
}

# ===================================================================
#                                RUN
# ===================================================================
if __name__ == "__main__":
    final_state = graph.invoke(demo_input)

    print("\n>>> ✅ FINAL STATE <<<")
    for k, v in final_state.items():
        print(f"{k}: {v}")

    print("\nDemo complete. 🎉")