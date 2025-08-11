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

import argparse
import asyncio
import threading
import json, tempfile
import sys
import uuid
from pathlib import Path
from typing import Tuple, Dict, Any, Literal, Optional, Callable

# ========== Third-Party Packages ==========
from langchain_openai import ChatOpenAI
from langchain_benchmarks import registry
from langchain_core.tools.structured import StructuredTool
from langgraph.types import Command
from langchain_benchmarks import tool_usage
from langchain_benchmarks import clone_public_dataset
from langchain_benchmarks.utils import run_without_langsmith
from langchain_benchmarks.tool_usage import get_eval_config
from langchain_core.runnables import Runnable
from langchain_benchmarks.schema import ToolUsageTask
from langchain_benchmarks.tool_usage.agents import (
    apply_agent_executor_adapter,
)

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import (
    Profile,
    BasicInfo,
    PsychTraits,
    CooperationStyle,
    RiskTolerance,
    CommunicationStyle,
)
from src.agents.agent_langchain_benchmarks_full_stack import GeneralAgent
from src.agents_modules.action_system.action_system_base import ActionSystem

# ===================================================================
#                             Environment & default constants
# ===================================================================
from logs.logging_config import setup_logging

setup_logging()
import logging
logger = logging.getLogger(__name__)

# ===================================================================
#                             METHOD
# ===================================================================
class GeneralAgentFactory:
    """
    Wrap experimental_agent.GeneralAgent to符合 langchain-benchmarks 的
    llm_or_chain_factory 协议。

    Usage
    -----
    factory = GeneralAgentFactory(task)
    runnable = factory()            # 可多次调用，返回 Runnable
    out = runnable({"input": "abc"})
    """

    def __init__(
        self,
        task: ToolUsageTask,
        *,
        human: bool = False,
        hitl_mode: str = "off",
    ) -> None:
        self.task = task
        self.human = human
        self.hitl_mode = hitl_mode

    # ------ internal helpers ------------------------------------
    @staticmethod
    def _build_profile(toolkit: Dict[str, Any]) -> Profile:
        return Profile(
            basic=BasicInfo(
                name="BenchmarkAgent",
                role="tool_user",
                capabilities=list(toolkit.keys()),
                description="ExperimentalAgent wrapped for LC-Benchmarks Typewriter task.",
            ),
            psych=PsychTraits(
                cooperation=CooperationStyle.COOPERATIVE,
                risk_tolerance=RiskTolerance.LOW,
                exploration_rate=0.0,
                communication=CommunicationStyle.CONCISE,
            ),
        )

    # ------ factory callable ------------------------------------
    def __call__(self) -> Callable[[Dict[str, str]], Dict[str, Any]]:
        env = self.task.create_environment()
        toolkit = {t.name: t for t in env.tools}

        agent = GeneralAgent(
            profile=self._build_profile(toolkit),
            environment_layout={},
            launch_gui=False,
            llm_temperature=0.0,
            action_sys=ActionSystem(toolkit=toolkit),
            human=self.human,
            scenario="langchain_benchmarks",
            output_mode="auto",
        )

        agent.perception.input_queue = agent.input_queue
        agent.perception.main_loop = None

        async def _runner(inputs: Dict[str, str]) -> Dict[str, Any]:
            """Second-level async runnable -> sync via langchain wrapper."""
            await agent.graph.ainvoke({"input": inputs["input"]})
            answer = agent.experiment_logger.logs[-1]["result"]
            steps = agent.experiment_logger.logs[-1]["actions"]
            return {
                "output": answer,
                "intermediate_steps": steps,
            }

        runnable: Runnable = Runnable(_runner)

        return apply_agent_executor_adapter(
            runnable, state_reader=env.read_state
        )

def echo_tool(text: str, **kwargs) -> Dict[str, Any]:
    """Minimal required echo tool for benchmark compatibility."""
    return {"success": True, "echo": text}

def ensure_echo(toolkit: Dict[str, Any]) -> None:
    """Ensure that the 'echo' tool exists in the toolkit."""
    if "echo" not in toolkit:
        toolkit["echo"] = echo_tool

def build_profile(toolkit: Dict[str, Any]) -> Profile:
    """Construct a Profile based on available tools (capabilities)."""
    return Profile(
        basic=BasicInfo(
            name="BenchmarkAgent",
            role="tool_user",
            capabilities=list(toolkit.keys()),
            description="Agent configured for LangChain Benchmarks Tool-Usage tasks.",
        ),
        psych=PsychTraits(
            cooperation=CooperationStyle.COOPERATIVE,
            risk_tolerance=RiskTolerance.LOW,
            exploration_rate=0.0,
            communication=CommunicationStyle.CONCISE,
        ),
    )

def create_persistent_agent(toolkit, loop, *, human: bool) -> GeneralAgent:
    """
    Create an initial GeneralAgent with echo tool only.
    The toolkit is later replaced per task via update_agent_for_env.
    """
    profile = build_profile(toolkit)

    action_sys = ActionSystem(
        toolkit=toolkit,
        action_registry={"echo": echo_tool},
    )

    agent = GeneralAgent(
        profile=profile,
        environment_layout={},
        launch_gui=False,
        llm_temperature=0.0,
        action_sys=action_sys,
        human=human,
        scenario="langchain_benchmarks",
        output_mode="text",
    )

    agent.perception.input_queue = agent.input_queue
    agent.perception.main_loop = loop
    return agent

def update_agent_for_env(agent: GeneralAgent, env: Any) -> None:
    """
    Update an existing agent to match the toolset and environment of a new task.
    Keeps 'echo' tool for compatibility.
    """
    toolkit = {t.name: t for t in env.tools}
    ensure_echo(toolkit)

    agent.action_sys.toolkit = toolkit
    agent.profile.basic.capabilities = list(toolkit.keys())
    agent.env = env

async def run_one_task(
    agent: GeneralAgent,
    task: Dict[str, Any],
    *,
    hitl_mode: Literal["off", "cli", "auto"] = "off",
) -> Dict[str, Any]:
    """
    Run a single benchmark task and handle optional human-in-the-loop (HITL) review.

    Parameters:
        agent (GeneralAgent): The agent instance.
        task (dict): The benchmark task input.
        hitl_mode (str): One of ['off', 'cli', 'auto'].

    Returns:
        dict: Task result metrics.
    """
    state = await agent.graph.ainvoke({"input": task["question"]})

    while "__interrupt__" in state:
        intr = state["__interrupt__"][0]
        plan = intr.value["raw"]

        if hitl_mode == "off":
            state = await agent.graph.ainvoke(Command(resume={intr.id: plan}))
            continue

        if hitl_mode == "auto":
            logger.info("AUTO-APPROVE interrupt – task: %s", intr.value.get("task"))
            state = await agent.graph.ainvoke(Command(resume={intr.id: plan}))
            continue

        # ─── CLI manual review ─────────────────────────
        print("\n======= AI-Generated PDDL Plan =======\n")
        print(plan.get("pddl_plan", ""))
        print("\nSummary:", plan.get("answer", ""))
        print("======================================\n")

        while True:
            choice = input("Accept (y) / Paste new PDDL (p) / Quit (q): ").strip().lower()
            if choice in {"y", "p", "q"}:
                break

        if choice == "q":
            raise SystemExit("Process terminated by user.")

        if choice == "p":
            print("Paste new PDDL (press Enter then Ctrl-D):")
            plan["pddl_plan"] = sys.stdin.read()

        state = await agent.graph.ainvoke(Command(resume={intr.id: plan}))

    return agent.experiment_logger.logs[-1]["metrics"]

async def main(args):
    #tasks = registry["tool_usage"][args.split]()
    task = registry["Tool Usage - Typewriter (1 tool)"]
    env = task.create_environment()
    toolkit = {t.name: t for t in env.tools}
    ensure_echo(toolkit)
    #eval_cfg = get_eval_config(output_evaluation="qa")

    #logger.info("Loaded %d examples from '%s'", task)

    loop = asyncio.get_running_loop()

    # Determine whether human-in-the-loop is enabled
    human_enabled: bool = args.human or args.auto_approve
    hitl_mode: Literal["off", "cli", "auto"] = (
        "cli" if args.human else "auto" if args.auto_approve else "off"
    )

    # Create a reusable agent
    agent = create_persistent_agent(toolkit, loop, human=human_enabled)
    update_agent_for_env(agent, env)
    task = {"question": "Typing: abc"}
    metrics = await run_one_task(agent, task, hitl_mode=hitl_mode)

    # # Run tasks
    # metrics_all = []
    # total = 0
    # for idx, ex in enumerate(task, 1):
    #     env = task.create_environment()
    #     update_agent_for_env(agent, env)
    #     total += 1
    #     logger.info("🚀 Example %d / %d – %s", idx, total, ex["input"][:60])
    #     metrics = await run_one_task(agent, task, hitl_mode=hitl_mode)
    #     metrics_all.append(metrics)
    #
    # Save results
    out_path = Path("results") / "benchmark_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    logger.info("✅ Benchmark complete. Metrics saved to %s", out_path)
    print(f"✓ Metrics saved → {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        default="basic",
        help="Dataset split key from registry['tool_usage']",
    )
    parser.add_argument(
        "--human",
        action="store_true",
        help="Enable interactive CLI approval for interruptions.",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Automatically approve interruptions (for logging intervention count only).",
    )
    args = parser.parse_args()

    asyncio.run(main(args))