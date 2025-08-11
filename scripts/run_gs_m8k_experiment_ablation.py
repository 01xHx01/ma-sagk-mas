"""
@File: run_agent_bench_experiment$.py
@Author: 10045
@Date: 2025/8/2
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================
from __future__ import annotations

# ========== Standard Library ==========
import asyncio
import logging
import re
import math
import random
import uuid
import numpy as np
from typing import Any, Dict, List, Sequence
import pandas as pd
import matplotlib.pyplot as plt

# ========== Third-Party Packages ==========
from datasets import load_dataset
from langgraph.types import Command
from langfuse.langchain import CallbackHandler
from langfuse import get_client

# ========== Internal Application Modules ==========
from src.agents.agent_gsm8k_without_knowledge import GeneralAgent
from src.agents_modules.action_system.action_system_base import ActionSystem
from src.agents_modules.profiling import Profile, BasicInfo, PsychTraits, \
    CooperationStyle, RiskTolerance, CommunicationStyle
from src.schemas.memory_item import MemoryItem, MsgRole
from config import BASE_DIR

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
from logs.logging_config import setup_logging            # project-wide
setup_logging()

logger = logging.getLogger(__name__)

RESULT_DIR = BASE_DIR / "results" / "gsm8k_ablation"
RESULT_CSV = RESULT_DIR / "gsm8k_agent_summary.csv"
RESULT_CSV.parent.mkdir(parents=True, exist_ok=True)

langfuse = get_client()
langfuse_handler = CallbackHandler()

# ===================================================================
#                             CONSTANTS
# ===================================================================
N_TRIALS: int = 1
TASKS_PER_TRIAL: int = 1
LLM_TEMPERATURE: float = 0.0
SEED: int = 42

# ===================================================================
#                             METHOD
# ===================================================================
def build_profile() -> Profile:
    return Profile(
        basic=BasicInfo(
            name="GSM8KAgent",
            role="math_solver",
            capabilities=["deep_reasoning","primitive_reasoning"],
            description="Solves multi-step math problems",
        ),
        psych=PsychTraits(
            cooperation=CooperationStyle.COOPERATIVE,
            risk_tolerance=RiskTolerance.LOW,
            exploration_rate=0.0,
            communication=CommunicationStyle.CONCISE,
        ),
    )

def create_agent(loop, *, human: bool = False) -> GeneralAgent:
    profile = build_profile()

    action_sys = ActionSystem(
        toolkit={},
        action_registry={},
    )
    agent = GeneralAgent(
        profile=profile,
        environment_layout={},
        launch_gui=False,
        llm_temperature=LLM_TEMPERATURE,
        action_sys=action_sys,
        human=human,
        scenario="gsm8k_reasoning_ablation",
        output_mode="text",
    )

    agent.perception.input_queue = agent.input_queue
    agent.perception.main_loop = loop
    return agent

async def send_bench_feedback(
    agent: GeneralAgent,
    thread_id: str,
    task_id: str,
    correct: bool,
    pred: str,
    gold: str,
) -> Dict[str, Any]:
    fb_item = MemoryItem(
        msg_role = MsgRole.FEEDBACK,
        agent_id = "bench_runner",
        task_id  = task_id,
        type     = "eval",
        content  = "prediction_verification",
        meta     = {
            "predicted": pred,
            "gold": gold,
            "success": correct,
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
            "callbacks": [langfuse_handler],
        },
    )

def math_tool(params: str, **kwargs) -> Dict[str, Any]:
    try:
        result = eval(params, {"__builtins__": {}})
        return {"success": True, "result": result}
    except Exception as e:
        return {"success": False, "error": str(e)}

def extract_gold_answer(answer_text: str) -> str:
    """Grab the final numeric answer after the `####` marker."""
    m = re.search(r"####\s*([-+]?[0-9]+)", answer_text)
    return m.group(1) if m else answer_text.strip()

def extract_pred_answer(agent_output: str) -> str:
    """Heuristically pull a number from the agent's final output block."""
    if isinstance(agent_output, str):
        m = re.search(r"[-+]?[0-9]+", agent_output)
        return m.group(0) if m else agent_output.strip()
    if isinstance(agent_output, list):
        # iterate reversed to grab the last numeric result
        for step in reversed(agent_output):
            if isinstance(step, dict):
                maybe = step.get("result") or step.get("output")
                if isinstance(maybe, (int, float, str)):
                    return str(maybe)
    return str(agent_output)

# ===================================================================
#                             MAIN
# ===================================================================
async def run_one(i, agent: GeneralAgent, sample: Dict[str, str], idx: int) -> Dict[str, Any]:
    question = sample["question"]
    gold = extract_gold_answer(sample["answer"])

    thread_id = f"trial-{i}-{uuid.uuid4().hex}"
    state = await agent.graph.ainvoke(
        {"input": question},
        config={
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 200,
            "callbacks": [langfuse_handler],
        },
    )

    pred_str = state.get("final_output") or state.get("output", "")
    pred = extract_pred_answer(pred_str)
    correct = pred == gold
    logger.info("[%d] pred=%s | gold=%s | %s", idx, pred, gold, "✔" if correct else "✘")
    agent.experiment_logger.log_result(getattr(state.get("perception_item"), "task_id", "unknown"),correct)
    state = await send_bench_feedback(agent, thread_id, getattr(state.get("perception_item"), "task_id", "unknown"), correct, pred, gold)

    metrics = agent.experiment_logger.logs[-1]["metrics"].to_dict()
    return {
        "idx": idx,
        "question": question,
        "gold": gold,
        "predicted": pred,
        "correct": correct,
        **metrics,
    }

async def run_trial(trial_idx: int, n_tasks: int) -> pd.DataFrame:
    """Run one trial and return per‑sample DataFrame."""
    # deterministic subset (seed offset by trial idx for diversity)
    rng = random.Random(SEED + trial_idx)
    all_ids = list(range(1319))  # GSM8K test size
    rng.shuffle(all_ids)
    subset_ids = all_ids[:n_tasks]

    ds = load_dataset("gsm8k", "main", split="test").select(subset_ids)

    # fresh agent each trial
    action_sys = ActionSystem(toolkit={"math": math_tool}, action_registry={"math": math_tool})
    agent = GeneralAgent(
        profile=build_profile(),
        environment_layout={},
        action_sys=action_sys,
        launch_gui=False,
        llm_temperature=LLM_TEMPERATURE,
        scenario="gsm8k",
        output_mode="text",
    )
    try:
        rows: List[Dict[str, Any]] = []
        for i, sample in enumerate(ds):
            try:
                row = await run_one(trial_idx, agent, sample, i)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Sample %d crashed: %s", i, exc)
                row = {
                    "idx": i,
                    "question": sample["question"],
                    "gold": extract_gold_answer(sample["answer"]),
                    "predicted": "ERROR",
                    "correct": False,
                }
            rows.append(row)

        df = pd.DataFrame(rows)
        csv_path = RESULT_DIR / f"gsm8k_trial_{trial_idx:02d}.csv"
        df.to_csv(csv_path, index=False)
        logger.info("Trial %d saved → %s", trial_idx, csv_path)
        return df
    finally:
        agent.memory.close()

async def main(trials: int, tasks_per_trial: int) -> None:
    trial_accs: List[float] = []
    summary_rows: List[Dict[str, Any]] = []

    for t in range(trials):
        df_trial = await run_trial(t, tasks_per_trial)
        acc = df_trial["correct"].mean()
        trial_accs.append(acc)
        summary_rows.append({"trial": t, "n": len(df_trial), "accuracy": acc})

    # overall stats
    grand_acc = np.mean(trial_accs)
    summary_rows.append({"trial": "all", "n": tasks_per_trial * trials, "accuracy": grand_acc})

    df_summary = pd.DataFrame(summary_rows)
    summary_csv = RESULT_DIR / "gsm8k_trial_summary.csv"
    df_summary.to_csv(summary_csv, index=False)
    logger.info("Summary saved → %s", summary_csv)

    # ─── visualization ────────────────────────────────────────────────────
    ci95 = 1.96 * np.std(trial_accs, ddof=1) / math.sqrt(len(trial_accs)) if len(trial_accs) > 1 else 0.0

    plt.figure(figsize=(6, 4))
    plt.bar(range(trials), trial_accs, color="skyblue", edgecolor="black")
    plt.errorbar(range(trials), trial_accs, yerr=ci95, fmt="none", ecolor="black", capsize=5)
    plt.xticks(range(trials), [f"T{t}" for t in range(trials)])
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("GSM8K accuracy per trial")
    plt.tight_layout()

    fig_path = RESULT_DIR / "accuracy_by_trial.png"
    plt.savefig(fig_path, dpi=300)
    logger.info("Plot saved → %s", fig_path)

if __name__ == "__main__":
    import argparse, sys, warnings

    warnings.filterwarnings("ignore", category=UserWarning)

    p = argparse.ArgumentParser("GSM8K multi‑trial runner (simple)")
    p.add_argument("--trials", type=int, default=N_TRIALS, help="number of independent trials")
    p.add_argument("--tasks", type=int, default=TASKS_PER_TRIAL, help="tasks per trial")
    args = p.parse_args()

    try:
        asyncio.run(main(args.trials, args.tasks))
    except KeyboardInterrupt:
        sys.exit("Interrupted by user")