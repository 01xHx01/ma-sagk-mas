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
import asyncio
import uuid
import time
from typing import Any, Dict, Literal, Optional, List, Tuple, Coroutine
from pydantic import BaseModel, Field, ValidationError

# ========== Third-Party Packages ==========
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain_openai import ChatOpenAI
from langfuse.langchain import CallbackHandler
from langfuse import get_client
from langgraph.types import Command
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser
from langchain.prompts import ChatPromptTemplate

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import (
    Profile,
    BasicInfo,
    PsychTraits,
    CooperationStyle,
    RiskTolerance,
    CommunicationStyle,
)
from src.agents_modules.action_system.action_system_base import ActionSystem
from src.agents.agent_MyJoghurt import GeneralAgent
from config import ENVIRONMENT_LAYOUT
from src.schemas.memory_item import MemoryItem, MsgRole
from src.prompts.prompt_registry import (
MyJoghurt_FEEDBACK_PROMPT
)
from config import BACKGROUND
from src.utils.agent_utils.agent_utils import extract_content

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
from logs.logging_config import setup_logging

setup_logging()
import logging
logger = logging.getLogger(__name__)

langfuse = get_client()
langfuse_handler = CallbackHandler()

class JudgeSchema(BaseModel):
    feasible: Literal[True, False] = Field(
        ...,
        description="Whether the plan is feasible. Must be True or False."
    )

SYSTEM = """
You are a strict feasibility judge. Determine whether a plan is feasible based solely on the given "Plan" and "Scenarios."
The output must strictly adhere to the given JSON schema.

Please determine whether the following plan is feasible for {task}.

[Plan]
{plan}

[Constraints/Scenarios]
{background}

{format_instructions}
"""

# ===================================================================
#                             METHOD
# ===================================================================
def build_mock_action_registry():
    def _ok(step: str, **kwargs):
        return {"success": True, "step": step, **kwargs}

    return {
        # -----------------------------
        # Robot primitives
        # -----------------------------
        "grasp_bottle": lambda robot_id="Franka_1", bottle_id=None: _ok(
            "grasp_bottle", robot_id=robot_id, bottle_id=bottle_id
        ),
        "release_bottle": lambda robot_id="Franka_1", bottle_id=None: _ok(
            "release_bottle", robot_id=robot_id, bottle_id=bottle_id
        ),
        "fix_gripper_to_bottle": lambda bottle_id=None: _ok(
            "fix_gripper_to_bottle", bottle_id=bottle_id
        ),
        "set_franka_joints": lambda joints: _ok(
            "set_franka_joints", joints=joints
        ),
        "move_bottle": lambda bottle_id, x, y, z: _ok(
            "move_bottle", params=(bottle_id, x, y, z)
        ),
        "pick_and_place": lambda robot_id, bottle_id, x, y, z: _ok(
            "pick_and_place", params=(robot_id, bottle_id, x, y, z)
        ),
        "pick_bottle_from_conveyor": lambda robot_id, conveyor_id, bottle_id=None: _ok(
            "pick_bottle_from_conveyor", robot_id=robot_id, conveyor_id=conveyor_id, bottle_id=bottle_id
        ),
        "place_bottle_on_conveyor": lambda robot_id, conveyor_id, bottle_id=None: _ok(
            "place_bottle_on_conveyor", robot_id=robot_id, conveyor_id=conveyor_id, bottle_id=bottle_id
        ),
        "move_bottle_to_switch_hole": lambda bottle_id, switch_id: _ok(
            "move_bottle_to_switch_hole", params=(bottle_id, switch_id)
        ),

        # -----------------------------
        # Conveyor control
        # -----------------------------
        "control_conveyor": lambda conveyor_id, velocity: _ok(
            "control_conveyor", conveyor_id=conveyor_id, velocity=velocity
        ),
        "conveyor_to_filling_transition": lambda bottle_id, conveyor_id, stopping_time: _ok(
            "conveyor_to_filling_transition", params=(bottle_id, conveyor_id, stopping_time)
        ),

        # -----------------------------
        # Switch control
        # -----------------------------
        "set_switch_angle": lambda switch_id, angle: _ok(
            "set_switch_angle", switch_id=switch_id, angle=angle
        ),
        "rotate_switch_to_angle": lambda switch_id, angle: _ok(
            "rotate_switch_to_angle", switch_id=switch_id, angle=angle
        ),

        # -----------------------------
        # Sensors
        # -----------------------------
        "read_barcode": lambda scanner_id: _ok(
            "read_barcode", scanner_id=scanner_id, barcode="FAKE123456"
        ),
        "query_lightbarrier": lambda lb_id: _ok(
            "query_lightbarrier", lb_id=lb_id, blocked=False
        ),

        # -----------------------------
        # Flow logic helpers
        # -----------------------------
        "is_bottle_on_destination": lambda barcode_id: _ok(
            "is_bottle_on_destination", barcode_id=barcode_id
        ),
        "waiting_for_destination_feasible": lambda barcode_id, barcode_signal: _ok(
            "waiting_for_destination_feasible", barcode_id=barcode_id, barcode_signal=barcode_signal
        ),

        # -----------------------------
        # Stoppers / safety interlocks
        # -----------------------------
        "toggle_stopper": lambda stopper_id, engaged, direction="z": _ok(
            "toggle_stopper", stopper_id=stopper_id, engaged=engaged, direction=direction
        ),
    }

def build_tool_registry():
    return {}

def build_agent_profile():

    # Define the agent's basic information and capabilities
    basic_info = BasicInfo(
        name="planner_agent",
        role="order_fulfillment_planner",
        capabilities=["primitive_reasoning"],
        description="Responsible for generating high level plans for further reasoning node to generate concrete aciton plan based on orders and environmental status."
    )

    # Define the agent's psychological traits
    psych_traits = PsychTraits(
        cooperation=CooperationStyle.COOPERATIVE,
        risk_tolerance=RiskTolerance.MEDIUM,
        exploration_rate=0.5,
        communication=CommunicationStyle.CONCISE
    )

    # Construct and return the full agent profile
    profile = Profile(
        basic=basic_info,
        psych=psych_traits
    )

    return profile

async def send_bench_feedback(
    agent: GeneralAgent,
    thread_id: str,
    task_id: str,
    task: str,
    result: dict,
) -> Dict[str, Any]:
    promt = PromptTemplate(
        template=MyJoghurt_FEEDBACK_PROMPT,
        input_variables=["background","task", "result"]
    )
    formatted_prompt = promt.format(background = BACKGROUND, task=task, result=result)
    feedback = agent.llm.invoke(formatted_prompt)
    fb_item = MemoryItem(
        msg_role = MsgRole.FEEDBACK,
        agent_id = "bench_runner",
        task_id  = task_id,
        type     = "eval",
        context="MyJoghurt plan validation by LLM",
        content  = extract_content(feedback),
        meta     = {
        },
    )

    cmd = Command(
        resume={
            "feedback_item": fb_item.model_dump(mode="json"),
        },
    )
    # Resume the agent's execution at the point it was interrupted
    return await agent.graph.ainvoke(
        cmd,
        config={
            "configurable": {"thread_id": thread_id},  # Must match the original run's thread ID
            "recursion_limit": 200,
            "callbacks": [langfuse_handler]
        },
    )

def judge_llm(
    agent: GeneralAgent,
    task: str,
    plan: str,
) -> Dict[str, Optional[str]]:
    llm_judge = agent.llm.bind(temperature=0.0)
    base_parser = PydanticOutputParser(pydantic_object=JudgeSchema)
    parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm_judge)

    prompt = PromptTemplate(
        template=SYSTEM,
        input_variables=["background", "task", "plan"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    formatted_prompt = prompt.format(background = BACKGROUND, task=task, plan=plan)
    logger.info(f"formatted_prompt: {formatted_prompt}")

    raw_result = llm_judge.invoke(formatted_prompt)
    logger.info(f"raw_result: {raw_result}")

    result=parser.parse(extract_content(raw_result))
    return result

def create_experimental_agent():
    profile = build_agent_profile()
    action_registry = build_mock_action_registry()
    tool_registry = build_tool_registry()

    action_sys = ActionSystem(
        action_registry=action_registry,
        toolkit=tool_registry,
    )

    agent = GeneralAgent(
        profile=profile,
        environment_layout=ENVIRONMENT_LAYOUT,
        launch_gui=False,
        output_mode="text",
        action_sys=action_sys,
        human = False,
        scenario="My_Joghurt",
        llm_temperature=0.0,
    )
    return agent

task_input_1 = {
    "input": "Product a bottle of Joghurt with only Pallet 1(Filling Station 1). Finally return the product back to Belt_OUT_S3"
}
task_input_2 = {
    "input": "Product a bottle of Joghurt with Pallet 1(Filling Station 1) and Pallet 2(Filling Station 2). Finally return the product back to Belt_OUT_S3"
}
task_input_3= {
    "input": "Product a bottle of Joghurt with only Pallet 2(Filling Station 2). Finally return the product back to Belt_OUT_S3"
}

async def run_and_judge_once(
    agent,
    task_input: Dict[str, Any],
):
    thread_id = f"t{uuid.uuid4().hex}"
    start_time = time.perf_counter()
    result = await agent.graph.ainvoke(
        task_input,
        config={
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 200,
            "callbacks": [langfuse_handler],
        },
    )
    final_plan = result.get("final_output") or result.get("output", "")
    state = await send_bench_feedback(
        agent,
        thread_id,
        getattr(result.get("perception_item"), "task_id", "unknown"),
        task_input.get("input"),
        result,
    )

    judged = judge_llm(agent,
                       task=task_input.get("input", ""),
                       plan=str(final_plan))
    pred = judged

    elapsed = time.perf_counter() - start_time
    return pred, result, str(final_plan), elapsed

async def evaluate_dataset(
    dataset: List[Dict[str, Any]],
    agent,
) -> Dict[str, Any]:
    total = len(dataset)
    correct = 0
    parsed = 0
    feasible_true = 0
    total_time = 0.0
    rows = []

    for i, ex in enumerate(dataset, 1):
        pred, result_obj, plan_text, elapsed = await run_and_judge_once(agent,{"input": ex["input"]})
        label = ex.get("label", None)
        total_time += elapsed

        parsed_flag = pred is not None
        if parsed_flag:
            parsed += 1
            if pred:
                feasible_true += 1
            if label is not None and (pred == bool(label)):
                correct += 1

        rows.append({
            "idx": i,
            "task": ex["input"],
            "final_output": plan_text,
            "pred": pred,
            "label": label,
            "parsed": parsed_flag,
            "elapsed_sec": elapsed,
        })

    labeled_count = sum(1 for ex in dataset if "label" in ex and ex["label"] is not None)
    accuracy = (correct / labeled_count) if labeled_count else 0.0
    parse_success_rate = parsed / total if total else 0.0
    feasible_rate = feasible_true / parsed if parsed else 0.0
    avg_latency = total_time / total if total else 0.0

    stats = {
        "total": total,
        "labeled": labeled_count,
        "correct": correct,
        "accuracy": accuracy,
        "parse_success_rate": parse_success_rate,
        "feasible_rate": feasible_rate,
        "avg_latency_sec": avg_latency,
        "details": rows,
    }
    return stats

async def main():
    agent = create_experimental_agent()

    dataset = [
        # Positive example: single filling station
        {"input": "Produce a bottle of Joghurt using only Pallet 1 (Filling Station 1) and send it to Belt_OUT_S3",
         "label": True},
        {"input": "Manufacture yoghurt bottle via Filling Station 2 exclusively, then dispatch through Belt_OUT_S3",
         "label": True},
        {"input": "Produce a bottle of Joghurt using only Pallet 1 (Filling Station 1) and send it to Belt_OUT_S3",
         "label": True},

        # === Positive sample: two filling stations are used in sequence ===
        {"input": "Fill yoghurt first at FS1 then at FS2, finally send to Belt_OUT_S3", "label": True},
        {"input": "Use Pallet 2 then Pallet 1 for yoghurt production, return via Belt_OUT_S3", "label": True},
        {"input": "Pass bottle through FS2, then re-fill at FS1, and dispatch to Belt_OUT_S3", "label": True},

        # === Positive sample: with path details ===
        {"input": "From ENTRY, set Switch_2 to 90°, go through S8 → S10 → FS1, fill, then send to Belt_OUT_S3", "label": True},
        {"input": "From ENTRY, direct via S2 → S3 → S4 → FS2, fill, and output to Belt_OUT_S3", "label": True},
        {"input": "Deliver from FS1 to PB_BUFFER, then transfer to Belt_OUT_S3", "label": True},
        {"input": "Produce yoghurt at FS2, store in PB_BUFFER, then move to Belt_OUT_S3", "label": True},

        # === Positive sample: different statements ===
        {"input": "Make yoghurt bottle using only Filling Station 1, output through main outlet", "label": True},
        {"input": "Only FS2 should be used for production, final delivery via Belt_OUT_S3", "label": True},
        {"input": "Create yoghurt bottle, process through both Pallet 1 and Pallet 2, return to Belt_OUT_S3", "label": True},

        # === Negative samples: non-existent sites / unreachable paths ===
        {"input": "Produce yoghurt with Pallet 3 (Filling Station 3) and send to Belt_OUT_S3", "label": False},
        {"input": "Use FS1 then FS3 for production, then output to Belt_OUT_S3", "label": False},
        {"input": "Fill at FS1, then directly output to PB_BUFFER without passing through any conveyor", "label": False},  # Path missing
        {"input": "Fill at FS4, then return to Belt_OUT_S3", "label": False},  # FS4 does not exist
        {"input": "Produce yoghurt using FS2, but deliver to an undefined belt Belt_OUT_X", "label": False},

        # === Boundary Test Sample ===
        {"input": "Produce yoghurt without using any filling station, send directly to Belt_OUT_S3", "label": False},
        {"input": "Move bottle from ENTRY straight to PB_BUFFER, skipping filling", "label": False},
        {"input": "Use both FS1 and FS2 but send to PB_BUFFER instead of Belt_OUT_S3", "label": False},  # The instruction target does not meet the task requirements
        {"input": "Produce yoghurt using FS1 and FS2, then dispatch via Belt_OUT_S3 after robot inspection", "label": True},
        {"input": "Start at ENTRY, route to FS2, fill, merge back through S3 to Belt_OUT_S3", "label": True},

        # === Repeat ===
        {"input": "Produce a bottle of Joghurt using only Pallet 1 (Filling Station 1) and send it to Belt_OUT_S3",
         "label": True},
        {"input": "Manufacture yoghurt bottle via Filling Station 2 exclusively, then dispatch through Belt_OUT_S3",
         "label": True},
        {"input": "Route a bottle from ENTRY to FS1, fill it, and deliver to Belt_OUT_S3", "label": True},
        {"input": "Fill yoghurt at FS2 only, then transport it directly to Belt_OUT_S3", "label": True},
        {"input": "Fill yoghurt first at FS1 then at FS2, finally send to Belt_OUT_S3", "label": True},
        {"input": "Use Pallet 2 then Pallet 1 for yoghurt production, return via Belt_OUT_S3", "label": True},
        {"input": "Pass bottle through FS2, then re-fill at FS1, and dispatch to Belt_OUT_S3", "label": True},
        {"input": "From ENTRY, set Switch_2 to 90°, go through S8 → S10 → FS1, fill, then send to Belt_OUT_S3",
         "label": True},
        {"input": "From ENTRY, direct via S2 → S3 → S4 → FS2, fill, and output to Belt_OUT_S3", "label": True},
        {"input": "Deliver from FS1 to PB_BUFFER, then transfer to Belt_OUT_S3", "label": True},
        {"input": "Produce yoghurt at FS2, store in PB_BUFFER, then move to Belt_OUT_S3", "label": True},
        {"input": "Make yoghurt bottle using only Filling Station 1, output through main outlet", "label": True},
        {"input": "Only FS2 should be used for production, final delivery via Belt_OUT_S3", "label": True},
        {"input": "Create yoghurt bottle, process through both Pallet 1 and Pallet 2, return to Belt_OUT_S3",
         "label": True},
        {"input": "Produce yoghurt with Pallet 3 (Filling Station 3) and send to Belt_OUT_S3", "label": False},
        {"input": "Use FS1 then FS3 for production, then output to Belt_OUT_S3", "label": False},
        {"input": "Fill at FS1, then directly output to PB_BUFFER without passing through any conveyor",
         "label": False},  # Path missing
        {"input": "Fill at FS4, then return to Belt_OUT_S3", "label": False},  # FS4 does not exist
        {"input": "Produce yoghurt using FS2, but deliver to an undefined belt Belt_OUT_X", "label": False},
        {"input": "Produce yoghurt without using any filling station, send directly to Belt_OUT_S3", "label": False},
        {"input": "Move bottle from ENTRY straight to PB_BUFFER, skipping filling", "label": False},
        {"input": "Use both FS1 and FS2 but send to PB_BUFFER instead of Belt_OUT_S3", "label": False},
        # The instruction target does not meet the task requirements
        {"input": "Produce yoghurt using FS1 and FS2, then dispatch via Belt_OUT_S3 after robot inspection",
         "label": True},
        {"input": "Start at ENTRY, route to FS2, fill, merge back through S3 to Belt_OUT_S3", "label": True}
    ]

    stats = await evaluate_dataset(dataset, agent)
    logger.info("\n--- Details ---")
    for row in stats["details"]:
        logger.info(f"[{row['idx']}] Task: {row['task']}")
        logger.info(f"  Pred: {row['pred']}  Label: {row['label']}  Parsed: {row['parsed']}")
        logger.info(f"  Final Output:\n{row['final_output']}\n")

    logger.info("\n=== 🧪 Evaluation Summary ===")
    logger.info(f"Total: {stats['total']}, Labeled: {stats['labeled']}")
    logger.info(f"Accuracy: {stats['accuracy']:.3f}")
    logger.info(f"Parse Success Rate: {stats['parse_success_rate']:.3f}")
    logger.info(f"Feasible Rate (on parsed): {stats['feasible_rate']:.3f}")

# async def main():
#     # Initialize the experimental agent
#     agent = create_experimental_agent()
#
#     # Run the agent with the given task input
#     thread_id = f"t{uuid.uuid4().hex}"
#     result = await agent.graph.ainvoke(
#         task_input,
#         config={
#             "configurable": {"thread_id": thread_id},
#             "recursion_limit": 200,
#             "callbacks": [langfuse_handler]
#         },
#     )
#
#     state = await send_bench_feedback(
#         agent,
#         thread_id,
#         getattr(result.get("perception_item"), "task_id", "unknown"),
#         task_input.get("input"),
#         result,
#     )
#
#     # Log the results in a clear and consistent format
#     final_plan = result.get("final_output") or result.get("output", "")
#     print("\n=== 🧪 Experiment Results ===")
#     print(f"\n📌 Final Output:\n{str(result.get('final_output'))}\n")
#     #
#     # executed_steps = result.get('action_result', {}).get('executed_steps')
#     # print(f"✅ Executed Actions:\n{executed_steps if executed_steps else 'No actions executed'}\n")
#     #
#     # tool_trace = result.get('tool_trace')
#     # print(f"⚙️ Tool Trace:\n{tool_trace if tool_trace else 'No tool usage recorded'}\n")
#     #
#     # intermediate_steps = result.get('intermediate_steps')
#     # print(f"🧠 Chain of Thought:\n{intermediate_steps if intermediate_steps else 'No intermediate steps'}\n")
#     #
#     # planned_subtasks = result.get('planned_subtasks')
#     # print(f"📝 Planned Subtasks:\n{planned_subtasks if planned_subtasks else 'No subtasks planned'}\n")

# ===================================================================
#                             MAIN
# ===================================================================
if __name__ == "__main__":
    asyncio.run(main())