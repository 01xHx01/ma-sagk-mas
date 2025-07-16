"""
@File: test_reasoning$.py
@Author: 10045
@Date: 2025/7/10
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import pytest

# ========== Internal Application Modules ==========
from src.agents_modules.cognition.planning import SubtaskSchema,PlanSchema
from src.agents_modules.cognition.reasoning import (
    ThoughtProcess,
    CoTReasoner,
    ToTReasoner,
    build_reasoner,
    REASONER_FACTORY,
    _DSPY_AVAILABLE,
)
from utils.deepseek_llm import DeepSeekLLM
from langchain_openai import ChatOpenAI

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
@pytest.fixture
def dummy_ctx():
    return {
        "llm": DeepSeekLLM(),
        #"llm": ChatOpenAI(model="gpt-4o-mini", temperature=0),
        "context_snips": [
            "Historical data: error rate below 5% during morning shifts.",
            "Warning: batch packaging delays commonly happen on line 3."
        ],
        "external": {
            "prompt": "Validate whether subtask parameters are complete, if not, reason step by step to refine."
        },
    }

# ===================================================================
#                             MAIN
# ===================================================================
def test_cot_reasoner_think_and_decide(dummy_ctx):
    reasoner = build_reasoner("cot")
    observation = (
        "Design an optimized maintenance plan for all robotic arms today, "
        "including inspection, lubrication, and recalibration steps. Please reason step by step."
    )
    thought = reasoner.think(observation, dummy_ctx)
    print("\n=== 🤖 COT Reasoner Thought ===")
    print(thought)

    assert isinstance(thought, ThoughtProcess)
    assert len(thought.reasoning_steps) > 1
    assert "inspection" in thought.final_answer.lower() or "lubrication" in thought.final_answer.lower()

    decision = reasoner.decide(thought, dummy_ctx, schema=PlanSchema)
    print("\n=== 🤖 COT Reasoner Decision ===")
    print(decision)
    assert isinstance(decision, dict)
    assert "subtasks" in decision

def test_tot_reasoner_think_and_decide(dummy_ctx):
    reasoner = build_reasoner("tot")
    observation = (
        "Design an optimized maintenance plan for all robotic arms today, "
        "including inspection, lubrication, and recalibration steps. Please reason step by step."
    )

    thought = reasoner.think(observation, dummy_ctx)
    print("\n=== 🤖 ToT Reasoner Thought ===")
    print(thought)

    assert isinstance(thought, ThoughtProcess)
    assert len(thought.reasoning_steps) >= 1
    assert "inspection" in thought.final_answer.lower() or "lubrication" in thought.final_answer.lower() or "recalibration" in thought.final_answer.lower()

    decision = reasoner.decide(thought, dummy_ctx, schema=PlanSchema)
    print("\n=== 🤖 ToT Reasoner Decision ===")
    print(decision)

    assert isinstance(decision, dict)
    assert "subtasks" in decision
    assert len(decision["subtasks"]) > 0

@pytest.mark.skipif(not _DSPY_AVAILABLE, reason="DSPy not installed or not configured")
def test_dspy_cot_reasoner_think_and_decide(dummy_ctx):
    reasoner = build_reasoner("dspy_cot")

    observation = (
        "Design an optimized maintenance plan for all robotic arms today, "
        "including inspection, lubrication, and recalibration steps. Please reason step by step."
    )

    # ---------- think ----------
    thought = reasoner.think(observation, dummy_ctx)
    print("\n=== 🤖 DSPy-CoT Reasoner Thought ===")
    print(thought)

    assert isinstance(thought, ThoughtProcess)
    assert len(thought.reasoning_steps) >= 1
    assert "inspection" in thought.final_answer.lower() or "lubrication" in thought.final_answer.lower() or "recalibration" in thought.final_answer.lower()

    # ---------- decide ----------
    decision = reasoner.decide(thought, dummy_ctx, schema=PlanSchema)
    print("\n=== 🤖 DSPy-CoT Reasoner Decision ===")
    print(decision)

    assert isinstance(decision, dict)
    assert "subtasks" in decision
    assert isinstance(decision["subtasks"], list)
    assert len(decision["subtasks"]) > 0

@pytest.mark.skipif(not _DSPY_AVAILABLE, reason="DSPy not available")
def test_dspy_verify_reasoner_think_and_decide(dummy_ctx):
    reasoner = build_reasoner("dspy_verify")
    observation = (
        "Design an optimized maintenance plan for all robotic arms today, "
        "including inspection, lubrication, and recalibration steps. Please reason step by step."
    )

    # ---------- think ----------
    thought = reasoner.think(observation, dummy_ctx)
    print("\n=== 🤖 DSPy-Verify Reasoner Thought ===")
    print(thought)

    assert isinstance(thought, ThoughtProcess)
    assert len(thought.reasoning_steps) >= 1
    assert "inspection" in thought.final_answer.lower() or "lubrication" in thought.final_answer.lower() or "recalibration" in thought.final_answer.lower()

    # ---------- decide ----------
    decision = reasoner.decide(thought, dummy_ctx, schema=PlanSchema)
    print("\n=== 🤖 DSPy-Verify Reasoner Decision ===")
    print(decision)

    assert isinstance(decision, dict)
    assert "subtasks" in decision
    assert len(decision["subtasks"]) > 0

@pytest.mark.skipif(not _DSPY_AVAILABLE, reason="DSPy not available")
def test_dspy_best_of_n_reasoner_think_and_decide(dummy_ctx):
    reasoner = build_reasoner("dspy_bon", k=3, threshold=0.0)
    observation = (
        "Design an optimized maintenance plan for all robotic arms today, "
        "including inspection, lubrication, and recalibration steps. Please reason step by step."
    )

    # ---------- think ----------
    thought = reasoner.think(observation, dummy_ctx)
    print("\n=== 🤖 DSPy-Best-of-N Reasoner Thought ===")
    print(thought)

    assert isinstance(thought, ThoughtProcess)
    assert len(thought.reasoning_steps) >= 1
    assert "inspection" in thought.final_answer.lower() or "lubrication" in thought.final_answer.lower() or "recalibration" in thought.final_answer.lower()

    # ---------- decide ----------
    decision = reasoner.decide(thought, dummy_ctx, schema=PlanSchema)
    print("\n=== 🤖 DSPy-Best-of-N Reasoner Decision ===")
    print(decision)

    assert isinstance(decision, dict)
    assert "subtasks" in decision
    assert len(decision["subtasks"]) > 0

@pytest.mark.skipif(not _DSPY_AVAILABLE, reason="DSPy not available")
def test_dspy_multichain_compare_reasoner_think_and_decide(dummy_ctx):
    reasoner = build_reasoner("dspy_mcc", n_chains=3)
    observation = (
        "Design an optimized maintenance plan for all robotic arms today, "
        "including inspection, lubrication, and recalibration steps. Please reason step by step."
    )

    # ---------- think ----------
    thought = reasoner.think(observation, dummy_ctx)
    print("\n=== 🤖 DSPy-MultiChainCompare Reasoner Thought ===")
    print(thought)

    assert isinstance(thought, ThoughtProcess)
    assert len(thought.reasoning_steps) >= 1
    assert "inspection" in thought.final_answer.lower() or "lubrication" in thought.final_answer.lower() or "recalibration" in thought.final_answer.lower()

    # ---------- decide ----------
    decision = reasoner.decide(thought, dummy_ctx, schema=PlanSchema)
    print("\n=== 🤖 DSPy-MultiChainCompare Reasoner Decision ===")
    print(decision)

    assert isinstance(decision, dict)
    assert "subtasks" in decision
    assert len(decision["subtasks"]) > 0

def test_cotlc_reasoner_think_and_decide(dummy_ctx):
    reasoner = build_reasoner("cotLC")

    observation = (
        "Design an optimized maintenance plan for all robotic arms today, "
        "including inspection, lubrication, and recalibration steps. Please reason step by step."
    )

    # ---------- think ----------
    thought = reasoner.think(observation, dummy_ctx)
    print("\n=== 🤖 CoT-LC Reasoner Thought ===")
    print(thought)

    assert isinstance(thought, ThoughtProcess)
    assert len(thought.reasoning_steps) >= 1
    assert "inspection" in thought.final_answer.lower() or "lubrication" in thought.final_answer.lower() or "recalibration" in thought.final_answer.lower()

    # ---------- decide ----------
    decision = reasoner.decide(thought, dummy_ctx, schema=PlanSchema)
    print("\n=== 🤖 CoT-LC Reasoner Decision ===")
    print(decision)

    assert isinstance(decision, dict)
    assert "subtasks" in decision
    assert isinstance(decision["subtasks"], list)
    assert len(decision["subtasks"]) > 0

def test_totlc_reasoner_think_and_decide(dummy_ctx):
    reasoner = build_reasoner("totLC")

    observation = (
        "Design an optimized maintenance plan for all robotic arms today, "
        "including inspection, lubrication, and recalibration steps. Please reason step by step."
    )

    # ---------- think ----------
    thought = reasoner.think(observation, dummy_ctx)
    print("\n=== 🤖 ToT-LC Reasoner Thought ===")
    print(thought)

    assert isinstance(thought, ThoughtProcess)
    assert len(thought.reasoning_steps) >= 1
    assert "inspection" in thought.final_answer.lower() or "lubrication" in thought.final_answer.lower() or "recalibration" in thought.final_answer.lower()

    # ---------- decide ----------
    decision = reasoner.decide(thought, dummy_ctx, schema=PlanSchema)
    print("\n=== 🤖 ToT-LC Reasoner Decision ===")
    print(decision)

    assert isinstance(decision, dict)
    assert "subtasks" in decision
    assert isinstance(decision["subtasks"], list)
    assert len(decision["subtasks"]) > 0

def test_verifylc_reasoner_think_and_decide(dummy_ctx):
    reasoner = build_reasoner("verifyLC")

    observation = (
        "Design an optimized maintenance plan for all robotic arms today, "
        "including inspection, lubrication, and recalibration steps. Please reason step by step."
    )

    # ---------- think ----------
    thought = reasoner.think(observation, dummy_ctx)
    print("\n=== 🤖 Verify-LC Reasoner Thought ===")
    print(thought)

    assert isinstance(thought, ThoughtProcess)
    assert len(thought.reasoning_steps) >= 1
    assert "inspection" in thought.final_answer.lower() or "lubrication" in thought.final_answer.lower() or "recalibration" in thought.final_answer.lower()

    # ---------- decide ----------
    decision = reasoner.decide(thought, dummy_ctx, schema=PlanSchema)
    print("\n=== 🤖 Verify-LC Reasoner Decision ===")
    print(decision)

    assert isinstance(decision, dict)
    assert "subtasks" in decision
    assert isinstance(decision["subtasks"], list)
    assert len(decision["subtasks"]) > 0

def test_selfconsistency_reasoner_think_and_decide(dummy_ctx):
    reasoner = build_reasoner("self_consistencyLC")

    observation = (
        "Design an optimized maintenance plan for all robotic arms today, "
        "including inspection, lubrication, and recalibration steps. Please reason step by step."
    )

    # ---------- think ----------
    thought = reasoner.think(observation, dummy_ctx)
    print("\n=== 🤖 Self-Consistency LC Reasoner Thought ===")
    print(thought)

    assert isinstance(thought, ThoughtProcess)
    assert len(thought.reasoning_steps) >= 1
    assert "inspection" in thought.final_answer.lower() or "lubrication" in thought.final_answer.lower() or "recalibration" in thought.final_answer.lower()

    # ---------- decide ----------
    decision = reasoner.decide(thought, dummy_ctx, schema=PlanSchema)
    print("\n=== 🤖 Self-Consistency LC Reasoner Decision ===")
    print(decision)

    assert isinstance(decision, dict)
    assert "subtasks" in decision
    assert isinstance(decision["subtasks"], list)
    assert len(decision["subtasks"]) > 0

def test_multiprompt_reasoner_think_and_decide(dummy_ctx):
    reasoner = build_reasoner("multi_promptLC")

    observation = (
        "Design an optimized maintenance plan for all robotic arms today, "
        "including inspection, lubrication, and recalibration steps. Please reason step by step."
    )

    # ---------- think ----------
    thought = reasoner.think(observation, dummy_ctx)
    print("\n=== 🤖 MultiPrompt Reasoner Thought ===")
    print(thought)

    assert isinstance(thought, ThoughtProcess)
    assert len(thought.reasoning_steps) >= 1
    assert "inspection" in thought.final_answer.lower() or "lubrication" in thought.final_answer.lower() or "recalibration" in thought.final_answer.lower()

    # ---------- decide ----------
    decision = reasoner.decide(thought, dummy_ctx, schema=PlanSchema)
    print("\n=== 🤖 MultiPrompt Reasoner Decision ===")
    print(decision)

    assert isinstance(decision, dict)
    assert "subtasks" in decision
    assert isinstance(decision["subtasks"], list)
    assert len(decision["subtasks"]) > 0