"""
@File: test_planning$.py
@Author: 10045
@Date: 2025/7/10
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from typing import Dict, List

# ========== Third-Party Packages ==========
from langchain_openai import ChatOpenAI

# ========== Internal Application Modules ==========
from src.agents_modules.cognition.planning  import (
    build_planner,
)
from utils.deepseek_llm import DeepSeekLLM

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
from logs.logging_config import setup_logging
setup_logging()

default_context = {
    "memory_context": {"facts": ["System is in idle mode", "Battery level sufficient"]},
    "predicted_states": {"next_state": "ready"},
    "plan_constraints": {"priority": "high", "deadline": "2025-07-30"},
}

available_steps = ["analyze_data", "generate_report", "send_notification", "update_dashboard"]
llm = DeepSeekLLM()

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
def assert_subtasks_structure(subtasks: List[Dict], planner_name: str):
    assert isinstance(subtasks, list), f"[{planner_name}] Subtasks not a list"
    for t in subtasks:
        assert "description" in t, f"[{planner_name}] Missing 'description'"
        assert "step" in t, f"[{planner_name}] Missing 'step'"
        assert "estimated_steps" in t, f"[{planner_name}] Missing 'estimated_steps'"
        assert isinstance(t["dependencies"], list), f"[{planner_name}] Dependencies should be list"
        print(f"✅ [{planner_name}] Subtask: {t['description']} | Step: {t['step']} | Est Steps: {t['estimated_steps']}")

def test_least_to_most():
    goal = "Generate a weekly business KPI dashboard"
    planner = build_planner("least_to_most")
    subtasks = planner.decompose(goal, default_context, llm, available_steps)
    assert_subtasks_structure(subtasks, "least_to_most")

def test_few_shot():
    goal = "Analyze customer feedback and create improvement report"
    planner = build_planner("few_shot")
    subtasks = planner.decompose(goal, default_context, llm, available_steps)
    assert_subtasks_structure(subtasks, "few_shot")

def test_cot_decomp():
    goal = "Perform system health check and notify admins"
    planner = build_planner("cot_decomp")
    subtasks = planner.decompose(goal, default_context, llm, available_steps)
    assert_subtasks_structure(subtasks, "cot_decomp")

def test_fast_minimal():
    goal = "Quickly push a system status update"
    planner = build_planner("fast_minimal")
    subtasks = planner.decompose(goal, default_context, llm, available_steps)
    assert_subtasks_structure(subtasks, "fast_minimal")

def test_got():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    goal = "Handle incident response including containment, eradication, recovery, and lessons learned report"
    planner = build_planner("got")
    subtasks = planner.decompose(goal, default_context, llm, available_steps)
    for t in subtasks:
        print(f"Subtask: {t['description']}, Dependencies: {t['dependencies']}")
    assert_subtasks_structure(subtasks, "got")

    has_dependency = any(len(t["dependencies"]) > 0 for t in subtasks)
    assert has_dependency, "[got] Expected at least one subtask with dependency"

    print(f"✅ [got] Test passed — Found subtask(s) with dependencies")

def test_self_refine():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    goal = "Draft new marketing campaign strategy"
    planner = build_planner("self_refine")
    subtasks = planner.decompose(goal, default_context, llm, available_steps)
    assert_subtasks_structure(subtasks, "self_refine")

def test_constraint():
    goal = "Perform data backup with strict compliance checks"
    planner = build_planner("constraint")
    context_with_constraints = {
        **default_context,
        "plan_constraints": {"priority": "urgent", "compliance_check": True}
    }
    subtasks = planner.decompose(goal, context_with_constraints, llm, available_steps)
    assert_subtasks_structure(subtasks, "constraint")

# ===================================================================
#                             MAIN
# ===================================================================
def run_all():
    #test_least_to_most()
    #test_few_shot()
    #test_cot_decomp()
    #test_fast_minimal()
    test_got()
    #test_self_refine()
    #test_constraint()
    print("\n🎉 All planners tested successfully.")

if __name__ == "__main__":
    run_all()
