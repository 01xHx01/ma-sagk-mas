"""
@File: run_langchain_benchmarks$.py
@Author: 10045
@Date: 2025/8/1
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================
from __future__ import annotations

# ========== Standard Library =========
import logging
import argparse, asyncio
from typing import Any, Dict, List
from dataclasses import asdict

# ========== Third-Party Packages ==========
from langchain_benchmarks import registry

# ========== Internal Application Modules ==========
from src.agents.agent_langchain_benchmarks_full_stack import GeneralAgent          # full agent
from src.agents_modules.action_system.action_system_base import ActionSystem
from src.agents_modules.profiling import Profile, BasicInfo, PsychTraits, \
    CooperationStyle, RiskTolerance, CommunicationStyle
from src.utils.experiment.experiment_logger import (
    ExperimentLogger,
    MetricSnapshot,
)
from config import BASE_DIR

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
from logs.logging_config import setup_logging            # project-wide
setup_logging()
logger = logging.getLogger(__name__)

# ===================================================================
#                             CONSTANTS
# ===================================================================
RESULT_DIR = BASE_DIR / "results"
STRINGS_TO_TYPE = [
    # repetition
    "a", "aa", "aaa", "aaaa", "aaaaa", "aaaaaa", "aaaaaaa", "aaaaaaaa", "aaaaaaaaa", "aaaaaaaaaa",

    # 3-letter
    "dog", "cat", "sun", "map", "box", "cup", "pen", "log", "bat", "key",

    # 4-letter
    "hand", "head", "book", "lamp", "door", "ball", "ship", "tree", "gold", "fish",

    # 5-letter
    "house", "horse", "apple", "light", "chair", "plant", "mouse", "train", "stone", "glass",

    # 6-letter
    "school", "church", "pencil", "bottle", "rocket", "window", "forest", "planet", "bridge", "circle",

    # 7-letter
    "teacher", "student", "picture", "morning", "cabinet", "blanket", "station", "journey", "counter", "monster",

    # 8-letter
    "computer", "keyboard", "elephant", "sandwich", "hospital", "umbrella", "painting", "building", "notebook",
    "passport",

    # 9-letter
    "university", "dictionary", "adventure", "apartment", "chocolate", "blueberry", "volunteer", "backspace",
    "situation", "injection",

    # 10-letter
    "information", "communication", "relationship", "celebration", "requirement", "journalist", "background",
    "technology", "basketball", "transplant"
]

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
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

def echo_tool(text: str, **_) -> Dict[str, Any]:
    return {"success": True, "echo": text}

def ensure_echo(toolkit: Dict[str, Any]) -> None:
    if "echo" not in toolkit:
        toolkit["echo"] = echo_tool

# ===================================================================
#                             METHOD
# ===================================================================
def create_agent(toolkit, loop, *, human: bool) -> GeneralAgent:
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

    agent.action_sys.toolkit = toolkit
    agent.profile.basic.capabilities = list(toolkit.keys())
    agent.env = env

# ------------------------------------------------------------------
#                 BENCHMARK EXECUTION HELPERS
# ------------------------------------------------------------------
async def run_one_task(
    agent: GeneralAgent,
    task: str,
) -> Dict[str, Any]:
    """Invoke graph once, return metrics dict (already finalised)."""
    question = f"Type the string {task} and return the document."
    await agent.graph.ainvoke({"input": question},config={"recursion_limit": 100})
    metrics_dc: MetricSnapshot = agent.experiment_logger.logs[-1]["metrics"]  # pylint: disable=protected-access
    return metrics_dc.to_dict()

async def main(args):
    # 1) Loading the dataset
    dataset = registry["Tool Usage - Typewriter (26 tools)"]

    # 2) Take the environment to construct Agent
    env = dataset.create_environment()
    toolkit = {t.name: t for t in env.tools}
    ensure_echo(toolkit)
    loop = asyncio.get_running_loop()
    agent     = create_agent(toolkit, loop, human=False)

    metrics_all: List[Dict[str, Any]] = []
    total = len(STRINGS_TO_TYPE)
    for task in STRINGS_TO_TYPE[: args.limit or total]:

        logger.info("🚀 Running %d / %s", task)
        metrics_dc = await run_one_task(agent, task)
        metrics_all.append(metrics_dc)
        # Clear the logger to prevent accumulation

    # 3) Summary of core indicators
    def _avg(key: str) -> float:
        nums = [d[key] for d in metrics_all if isinstance(d.get(key), (int, float))]
        return sum(nums) / len(nums) if nums else 0.0

    summary = {
        "split": args.split,
        "count": len(metrics_all),
        "TSR":   _avg("success_rate"),          # task-success-rate
        "CT_mu": _avg("latency_sec"),           # mean cycle-time
        "S_pm":  _avg("predicted_state_match"), # state-prediction match
        "MR@3":  _avg("memory_p_at_3_mean"),         # mean P@3
    }

    # Additional default metric means
    for k in metrics_all[0].keys():
        if k not in summary:
            summary[k] = _avg(k)

    # 4) Save CSV
    import pandas as pd
    out_csv = RESULT_DIR / "scenario1_full_agent.csv"
    pd.DataFrame([summary]).to_csv(out_csv, index=False)
    logger.info("✅ Summary saved → %s", out_csv)

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Run full-stack GeneralAgent on LC Benchmarks")
    parser.add_argument("--split", default="basic",
                        help="registry['tool_usage'] split key (default: basic)")
    parser.add_argument("--limit", type=int, default=100,
                        help="Debug – only run first N examples")
    args = parser.parse_args()

    asyncio.run(main(args))