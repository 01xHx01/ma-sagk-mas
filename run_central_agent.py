"""
@File: run_central_agent$.py
@Author: 10045
@Date: 2025/7/3
@Description: builds and runs a *single* central Agent that can simultaneously
process GUI input and programmatic messages.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations

import asyncio
import threading
from typing import Tuple, Dict, Any

# ========== Third-Party Packages ==========
from langchain_openai import ChatOpenAI

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import (
    Profile,
    BasicInfo,
    PsychTraits,
    CooperationStyle,
    RiskTolerance,
    CommunicationStyle,
)
from src.agents.general_agent import GeneralAgent
from config import ENVIRONMENT_LAYOUT

# ===================================================================
#                             Environment & default constants
# ===================================================================
from logs.logging_config import setup_logging
setup_logging()
import logging
logger = logging.getLogger(__name__)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
__all__ = ["run_central_agent", "create_central_agent"]

# ========== Demo action spaces ==========
def _build_action_registry() -> Dict[str, Any]:
    def adjust_speed(**kwargs):
        print("⚙️ [Action] Adjusting speed: %s", kwargs)
        return {"success": True, "detail": f"Speed adjusted to {kwargs.get('target_speed', 'default')} RPM"}

    def calibrate_motor(**kwargs):
        print("⚙️ [Action] Calibrating motor: %s", kwargs)
        return {"success": True, "detail": f"Motor calibrated to position {kwargs.get('position', 'default')}"}

    def check_alignment(**kwargs):
        print("⚙️ [Action] Checking alignment: %s", kwargs)
        return {"success": True, "detail": "Alignment OK"}

    def emergency_stop(**kwargs):
        logger.warning("⚠️ [Action] Emergency stop triggered!")
        return {"success": True, "detail": "Line stopped immediately."}

    def route_to_left(**kwargs):
        logger.info("↪️ [Action] Routing to left buffer...")
        return {"success": True, "detail": "Bottle routed to left buffer (Z5)."}

    def route_to_right(**kwargs):
        logger.info("↪️ [Action] Routing to right buffer...")
        return {"success": True, "detail": "Bottle routed to right buffer (Z6)."}

    def default_action(**kwargs):
        logger.warning("⚠️ [Action] No matched action found. Executing fallback.")
        return {"success": False, "detail": "Default fallback action executed (no specific action matched)."}

    return {
        "adjust_speed": adjust_speed,
        "calibrate_motor": calibrate_motor,
        "check_alignment": check_alignment,
        "emergency_stop": emergency_stop,
        "route_to_left": route_to_left,
        "route_to_right": route_to_right,
        "__default__": default_action,
    }

# ===================================================================
#                        PROFILE CONFIGURATION
# ===================================================================

def create_central_agent(
    loop: asyncio.AbstractEventLoop,
    *,
    start_gui: bool = True,
) -> GeneralAgent:
    profile = Profile(
        basic=BasicInfo(
            name="FactoryLineAgent",
            role="production_line_controller",
            capabilities=[
                "adjust_speed",
                "calibrate_motor",
                "check_alignment",
                "emergency_stop",
                "route_to_left",
                "route_to_right"
            ],
            description="Production line automatic sorting and control agent, supporting real-time status perception and dynamic path planning."
        ),
        psych=PsychTraits(
            cooperation=CooperationStyle.COOPERATIVE,
            risk_tolerance=RiskTolerance.MEDIUM,
            exploration_rate=0.3,
            communication=CommunicationStyle.CONCISE
        ),
    )

    agent = GeneralAgent(
        profile=profile,
        environment_layout=ENVIRONMENT_LAYOUT,
        launch_gui=start_gui,
        llm_temperature=0.0,
    )

    agent.action_sys.action_registry.update(_build_action_registry())

    agent.perception.input_queue = agent.input_queue
    agent.perception.main_loop = loop

    if start_gui and callable(getattr(agent.perception, "launch_gui", None)):
        threading.Thread(target=agent.perception.launch_gui, daemon=True).start()

    logger.info("✅ CentralAgent initialised and ready.")
    return agent

async def run_central_agent(start_gui: bool = True) -> Tuple[GeneralAgent, asyncio.Task]:
    loop = asyncio.get_running_loop()
    agent = create_central_agent(loop, start_gui=start_gui)

    async def queue_consumer() -> None:
        while True:
            item: Dict[str, Any] = await agent.input_queue.get()
            logger.info("↩︎  [CentralAgent]  received: %s", item)

            try:
                if item.get("terminate"):
                    logger.info("🛑 Termination signal processed – shutting consumer.")
                    break

                payload = {}
                if "memory_item" in item:
                    mem_item = item["memory_item"]
                    if not hasattr(mem_item, "content"):
                        logger.warning("Invalid memory_item (no .content). Skip.")
                        continue
                    payload = {"perception_item": mem_item}
                else:
                    text = item.get("input", "").strip()
                    if not text:
                        logger.debug("Empty input, skip.")
                        continue
                    payload = {"input": text}

                result = await agent.graph.ainvoke(payload)
                logger.info("✔︎ [CentralAgent] graph result: %s", result)

            except Exception as exc:
                logger.exception("❗ Exception in queue_consumer: %s", exc)
            finally:
                agent.input_queue.task_done()

    consumer_task = asyncio.create_task(queue_consumer())
    return agent, consumer_task

async def main():
    # 1️⃣ start central agent and its consumer
    central, consumer_task = await run_central_agent(start_gui=True)

    try:
        # keep the loop alive long enough for manual GUI testing
        await consumer_task
    finally:
        await central.input_queue.join()

if __name__ == "__main__":
    asyncio.run(main())