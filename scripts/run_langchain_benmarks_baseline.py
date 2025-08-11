"""
@File: run_langchain_benmarks_baseline$.py
@Author: 10045
@Date: 2025/8/3
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================
from __future__ import annotations

# ========== Standard Library ==========
import argparse, asyncio, time, statistics as stats
from pathlib import Path
from typing import Dict, Any, List

# ========== Third-Party Packages ==========
from langchain_benchmarks import registry
from langchain_benchmarks.tool_usage.agents import StandardAgentFactory
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd

# ========== Internal Application Modules ==========
from src.utils.experiment.experiment_logger import (
    ExperimentLogger,
)
from config import BASE_DIR
# ===================================================================
#                             ENVIRONMENT
# ===================================================================

# ===================================================================
#                             CONSTANTS
# ===================================================================
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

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
#                             METHOD
# ===================================================================
def build_factory(task, llm):
    """Return a StandardAgentFactory configured for the task."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{instructions}"),
        ("human", "{question}"),
        ("placeholder", "{agent_scratchpad}"),
    ])
    return StandardAgentFactory(task, llm, prompt)

async def run_one(factory, target: str) -> Dict[str, Any]:
    """Run one ToolUsageTask offline; return (task_name, success_rate)."""
    agent = factory()                 # fresh agent

    t0 = time.perf_counter()
    result: Dict[str, Any] = await agent.ainvoke(
        {"question": target}, config={"recursion_limit": 100}
    )
    dt = time.perf_counter() - t0

    out = result.get("output", "")
    state = result.get("state", "")
    ok = state == target

    return {
        "input": target,
        "success": ok,
        "latency_sec": round(dt, 3),
        "tool_calls": len(result.get("intermediate_steps", [])),
        "output": out,
        "env_state": state,
    }

# ===================================================================
#                             MAIN
# ===================================================================
async def main(limit: int | None):
    task = registry["Tool Usage - Typewriter (26 tools)"]
    llm  = ChatOpenAI(model="gpt-4o", temperature=0)
    factory = build_factory(task, llm)

    records: List[Dict[str, Any]] = []
    scope = STRINGS_TO_TYPE[:limit] if limit else STRINGS_TO_TYPE
    for idx, s in enumerate(scope, 1):
        res = await run_one(factory, s)
        print(f"[{idx:>2}/{len(scope)}] {s:<12} "
              f"{'✅' if res['success'] else '❌'}  "
              f"{res['latency_sec']:.2f}s  steps={res['tool_calls']}")
        records.append(res)

    succ_rate = sum(r["success"] for r in records) / len(records)
    mean_lat  = stats.mean(r["latency_sec"] for r in records)
    mean_call = stats.mean(r["tool_calls"]   for r in records)
    summary = {
        "count": len(records),
        "success_rate": round(succ_rate, 4),
        "latency_mu":   round(mean_lat, 3),
        "tool_calls_mu":round(mean_call, 2),
    }
    print("\n=== SUMMARY ===")
    for k, v in summary.items(): print(f"{k:>14}: {v}")

    df = pd.DataFrame(records)
    df.to_csv(RESULT_DIR / "typewriter26_gpt4o_results.csv", index=False)
    print(f"\nDetailed results saved to {RESULT_DIR/'typewriter26_gpt4o_results.csv'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark GPT-4o on LangChain Tool-Usage (26 tools) tasks.")
    parser.add_argument("--limit", type=int, default=90, help="nly run the first N samples")
    args = parser.parse_args()
    asyncio.run(main(args.limit))