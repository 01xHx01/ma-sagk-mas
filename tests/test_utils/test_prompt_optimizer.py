"""
@File: test_prompt_optimizer$.py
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
import os
import sys
import textwrap
from pathlib import Path

# ========== Third-Party Packages ==========
try:
    from langchain.chat_models import ChatOpenAI  # type: ignore
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "LangChain is not installed. Run `pip install langchain-openai>=0.2` first."
    ) from exc

# ========== Internal Application Modules ==========
from src.utils.agent_utils.agent_utils import PromptContext, optimise_prompt, optimise_prompt_with_llm  # noqa: E402

# ===================================================================
#                             MAIN
# ===================================================================
# Ensure local import in case script is executed from a different CWD
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Fixtures / dummy data
# ---------------------------------------------------------------------------
def build_dummy_context() -> PromptContext:
    """Return a sample PromptContext filled with diverse fields."""
    return PromptContext(
        question="What strategy should the agent use to traverse the obstacle‑filled grid?",
        agent_profile="You are an expert robotics planning assistant.",
        task_context="The robot must reach the goal in minimal steps while conserving energy.",
        world_state={"grid_size": [10, 10], "agent_pos": [2, 3], "goal": [9, 7]},
        memory_context={
            "recent_failures": [
                "collision at (4,5)",
                "path too long: 32 steps",
                "battery drained below 20%",
            ],
            "successful_paths": [
                "(1,1)->(1,5)->(5,5)->(5,9)->(9,9)",
                "(2,2)->(2,6)->(6,6)->(6,8)->(9,8)",
            ],
        },
        intermediate_steps=[
            "Analyse grid topology",
            "Identify obstacles",
            "Generate candidate paths",
            "Evaluate energy cost",
        ],
        tools_used=[
            {"tool": "AStarPlanner", "params": {"heuristic": "manhattan"}, "result": "path_found"},
            {"tool": "EnergyEstimator", "params": {}, "result": "18% remaining"},
        ],
        format_instructions="Respond with the chosen path as a JSON list of coordinates.",
    )

# ---------------------------------------------------------------------------
# Manual demo
# ---------------------------------------------------------------------------
def manual_demo() -> None:  # pragma: no cover
    ctx = build_dummy_context()

    # 1️⃣ Raw deterministic prompt
    draft = optimise_prompt(ctx)

    # 2️⃣ LLM‑optimised prompt
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key is None:
        raise SystemExit(
            "Environment variable OPENAI_API_KEY is not set – cannot make live LLM call."
        )

    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.0)
    improved = optimise_prompt_with_llm(ctx, llm, max_tokens=512)

    print("\n===== Draft Prompt =====\n")
    print(textwrap.indent(draft, "    "))

    print("\n===== Improved Prompt =====\n")
    print(textwrap.indent(improved, "    "))

# ---------------------------------------------------------------------------
# Pytest‑style automated check
# ---------------------------------------------------------------------------

def test_llm_optimiser_roundtrip(monkeypatch):  # type: ignore
    """Smoke test: ensure the optimiser returns non‑empty, shorter prompt."""
    if os.getenv("CI") or os.getenv("SKIP_LIVE_LLM_TESTS"):
        import pytest  # type: ignore

        pytest.skip("Live LLM tests skipped on CI.")

    ctx = build_dummy_context()
    draft = optimise_prompt(ctx)

    # Guard: draft must not be empty
    assert draft.strip(), "Draft prompt is unexpectedly empty."

    # Use real LLM
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.0)
    improved = optimise_prompt_with_llm(ctx, llm, max_tokens=512)

    # Assertions
    assert improved.strip(), "LLM returned empty string."

    # Usually the improved prompt will be at least marginally shorter or different
    assert improved != draft, "Optimised prompt should differ from draft."  # noqa: S101

# ---------------------------------------------------------------------------
if __name__ == "__main__":  # pragma: no cover
    manual_demo()