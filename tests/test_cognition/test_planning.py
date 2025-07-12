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
import pytest

# ========== Internal Application Modules ==========
from src.agents_modules.cognition.planning  import (
    LeastToMostPlanner,
    FewShotPlanner,
    CoTDecompPlanner,
    FastMinimalPlanner,
    BasePlanner,
)

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
class MockLLM:
    def invoke(self, prompt):
        class Response:
            content = """
            {
              "subtasks": [
                {
                  "description": "Analyze input data",
                  "estimated_steps": 2,
                  "dependencies": [],
                  "step": "analyze",
                  "params": {"method": "statistical"}
                },
                {
                  "description": "Generate report",
                  "estimated_steps": 1,
                  "dependencies": ["Analyze input data"],
                  "step": "report",
                  "params": {"format": "PDF"}
                }
              ]
            }
            """
        return Response()

@pytest.fixture
def simple_context():
    return {"scenario": "test"}

@pytest.fixture
def available_steps():
    return ["analyze", "report"]

# ===================================================================
#                             METHOD
# ===================================================================

# ===================================================================
#                             CLASS: ClassName
# ===================================================================

# ------------------------------------------------------------------ #
#                       Constructor
# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
#                       Public API Methods
# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
#                       Internal Methods
# ------------------------------------------------------------------ #

# ---------- ... ----------

# ~~~~~~ ... ~~~~~~

# >>>>>> ... <<<<<<

# ------------------------------------------------------------------ #
#                       Utility Methods / Static Helpers
# ------------------------------------------------------------------ #

# ===================================================================
#                             MAIN
# ===================================================================
def test_least_to_most_planner(simple_context, available_steps):
    planner = LeastToMostPlanner()
    llm = MockLLM()
    goal = "Perform data analysis and generate report"

    subtasks = planner.decompose(goal, simple_context, llm, available_steps)
    assert isinstance(subtasks, list)
    for sub in subtasks:
        assert sub["step"] in available_steps
        assert "description" in sub
        assert "params" in sub

def test_few_shot_planner(simple_context, available_steps):
    planner = FewShotPlanner()
    llm = MockLLM()
    goal = "Write a research paper"

    subtasks = planner.decompose(goal, simple_context, llm, available_steps)
    assert isinstance(subtasks, list)
    for sub in subtasks:
        assert "description" in sub

def test_cot_decomp_planner(simple_context, available_steps):
    planner = CoTDecompPlanner()
    llm = MockLLM()
    goal = "Plan a product launch event"

    subtasks = planner.decompose(goal, simple_context, llm, available_steps)
    assert isinstance(subtasks, list)
    for sub in subtasks:
        assert "description" in sub
        assert sub["params"]["explanation"]

def test_fast_minimal_planner(simple_context, available_steps):
    planner = FastMinimalPlanner()
    llm = MockLLM()
    goal = "Quickly evaluate the market"

    subtasks = planner.decompose(goal, simple_context, llm, available_steps)
    assert len(subtasks) == 1
    assert subtasks[0]["description"] == goal

def test_base_planner_not_implemented():
    planner = BasePlanner()
    with pytest.raises(NotImplementedError):
        planner.decompose("Test", {}, None, [])
