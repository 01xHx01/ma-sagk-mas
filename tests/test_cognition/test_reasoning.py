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
from src.agents_modules.cognition.reasoning import (
    CoTReasoner,
    ToTReasoner,
    build_reasoner,
    REASONER_FACTORY,
)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
class MockLLM:
    def invoke(self, prompt):
        class Response:
            content = "MockThought\nAnswer: MockAnswer"
        return Response()

@pytest.fixture
def dummy_ctx():
    return {
        "llm": MockLLM(),
        "context_snips": ["Fact A", "Fact B"],
        "external": {},
    }

# ===================================================================
#                             MAIN
# ===================================================================
def test_cot_reasoner_think_and_decide(dummy_ctx):
    reasoner = CoTReasoner()
    thought = reasoner.think("Test observation", dummy_ctx)
    assert "MockThought" in thought

    decision = reasoner.decide(thought, dummy_ctx)
    assert decision["content"] == "MockAnswer"
    assert decision["type"] == "message"

def test_tot_reasoner_think_and_decide(dummy_ctx):
    reasoner = ToTReasoner(beam=2, depth=2)
    thought = reasoner.think("Test observation", dummy_ctx)
    assert isinstance(thought, str)
    assert len(thought) > 0

    decision = reasoner.decide(thought, dummy_ctx)
    assert "content" in decision

@pytest.mark.parametrize("name", list(REASONER_FACTORY.keys()))
def test_reasoner_factory(name):
    if REASONER_FACTORY[name] is None:
        pytest.skip(f"Reasoner {name} not available in this build.")
    instance = build_reasoner(name)
    assert instance is not None
    assert hasattr(instance, "think")
    assert hasattr(instance, "decide")

def test_context_integration_in_prefix(dummy_ctx):
    reasoner = CoTReasoner()
    reasoner.recent_examples = ["Example 1", "Example 2"]
    reasoner.injected_reflections = ["Reflection 1"]

    cpack = reasoner.gather_context(dummy_ctx)
    prefix = reasoner.format_prefix(cpack)

    assert "Examples" in prefix
    assert "Past similar failures" in prefix
    assert "Relevant knowledge" in prefix