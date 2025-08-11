"""
@File: run_central_agent_sim$.py
@Author: 10045
@Date: 2025/7/23
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
import asyncio
import threading
import json
from omni.isaac.kit import SimulationApp
simulation_app = SimulationApp({"headless": False})

# ========== Third-Party Packages ==========
from omni.isaac.core import World
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core.objects.ground_plane import GroundPlane

# ========== Internal Application Modules ==========
from src.agents_modules.action_system.action_system_sim import SimActionAdapter
from src.agents_modules.perception.perception_adapter_sim import PerceptionAdapter
from src.agents_modules.profiling import (
    Profile,
    BasicInfo,
    PsychTraits,
    CooperationStyle,
    RiskTolerance,
    CommunicationStyle,
)
from src.agents_modules.perception.perception import PerceptionModule
from src.agents_modules.action_system.action_system_base import ActionSystem
from src.agents_modules.cognition.cognition_base import CognitionBase
from src.agents_modules.memory.memory_base import MemoryModule
from src.agents_modules.world_model.world_model_base import WorldModelBase
from src.agents.general_agent import GeneralAgent

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             METHOD
# ===================================================================
def create_central_agent_sim(world: World, loop: asyncio.AbstractEventLoop, start_gui: bool = False) -> GeneralAgent:
    # 1️⃣ Profile definition
    profile = Profile(
        basic=BasicInfo(
            name="FactoryLineAgent",
            role="production_line_controller",
            capabilities=[
                "set_franka_joints",
                "control_conveyor",
                "set_switch_angle",
                "rotate_switch_to_angle",
                "move_bottle",
                "toggle_stopper",
                "grasp_bottle",
                "release_bottle",
                "fix_gripper_to_bottle",
                "move_bottle_to_switch_hole"
            ],
            description="Production line sorting and control via Omniverse simulation."
        ),
        psych=PsychTraits(
            cooperation=CooperationStyle.COOPERATIVE,
            risk_tolerance=RiskTolerance.MEDIUM,
            exploration_rate=0.3,
            communication=CommunicationStyle.CONCISE
        )
    )

    # 2️⃣ Instantiate the agent
    agent = GeneralAgent(
        profile=profile,
        environment_layout={},  # fill as needed
        launch_gui=start_gui,
        llm_temperature=0.0,
    )

    # 3️⃣ Perception adapter
    perception_adapter = PerceptionAdapter(world)
    # Make available on agent
    agent.perception_adapter = perception_adapter
    # Hook into PerceptionModule for GUI if needed
    agent.perception.input_queue = agent.input_queue
    agent.perception.main_loop = loop
    if start_gui and callable(getattr(agent.perception, "launch_gui", None)):
        threading.Thread(target=agent.perception.launch_gui, daemon=True).start()

    # 4️⃣ Action adapter and registry
    sim_adapter = SimActionAdapter(env_mode="isaac", enable_socket=False)
    sim_adapter.bind_world(world)
    action_registry = {
        "set_franka_joints": sim_adapter.set_franka_joints,
        "control_conveyor": sim_adapter.control_conveyor,
        "set_switch_angle": sim_adapter.set_switch_angle,
        "rotate_switch_to_angle": sim_adapter.rotate_switch_to_angle,
        "move_bottle": sim_adapter.move_bottle,
        "toggle_stopper": sim_adapter.toggle_stopper,
        "grasp_bottle": sim_adapter.grasp_bottle,
        "release_bottle": sim_adapter.release_bottle,
        "fix_gripper_to_bottle": sim_adapter.fix_gripper_to_bottle,
        "move_bottle_to_switch_hole": sim_adapter.move_bottle_to_switch_hole
    }
    agent.action_sys.action_registry.update(action_registry)

    return agent

async def run_central_agent_sim(start_gui: bool = False):
    # Initialize simulation
    simulation_app = SimulationApp({"headless": False})
    world = World()
    world.scene.add_default_ground_plane()

    # Load USD assets
    add_reference_to_stage("/path/to/franka.usd", "/World/franka")
    add_reference_to_stage("/path/to/bottle.usd", "/World/bottle1")
    add_reference_to_stage("/path/to/switch.usd", "/World/switch0")
    add_reference_to_stage("/path/to/conveyor.usd", "/World/conveyor_0")
    add_reference_to_stage("/path/to/stopper.usd", "/World/stopper0")

    world.reset()

    # Create and configure agent
    loop = asyncio.get_running_loop()
    agent = create_central_agent_sim(world, loop, start_gui=start_gui)
    print("[✅] Central Agent Sim Initialized.")

    # Run simulation loop
    while simulation_app.is_running():
        world.step(render=True)

        # 1️⃣ Perceive environment
        state_snapshot = agent.perception.get_state_snapshot()
        obs_str = json.dumps(state_snapshot)

        # 2️⃣ Graph-based decision
        result = await agent.graph.ainvoke({"input": obs_str})

        # 3️⃣ Execute action if prescribed
        action = result.get("action") or result.get("action_step")
        params = result.get("params", {})
        if action:
            agent.action_sys.execute_action(action, params)

    simulation_app.close()

# ===================================================================
#                             MAIN
# ===================================================================
if __name__ == "__main__":
    asyncio.run(main())