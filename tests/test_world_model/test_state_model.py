"""
@File: demo_state_model$.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
import pytest

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import (
    Profile,
    BasicInfo,
    PsychTraits,
    CooperationStyle,
    RiskTolerance,
    CommunicationStyle
)
from src.agents_modules.world_model.state_model import (
    StateModel,
)
from src.agents_modules.memory.memory_item import MemoryItem
from utils.deepseek_llm import DeepSeekLLM
from config import ENVIRONMENT_LAYOUT

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
@pytest.fixture
def real_profile():
    basic_info = BasicInfo(
        name="DemoAgent",
        role="industrial_operator",
        capabilities=["detect", "sort", "feed bottles"],
        description="An agent responsible for operating and monitoring an industrial bottle line."
    )

    psych_traits = PsychTraits(
        cooperation=CooperationStyle.COOPERATIVE,
        risk_tolerance=RiskTolerance.MEDIUM,
        exploration_rate=0.6,
        communication=CommunicationStyle.FRIENDLY
    )

    return Profile(basic=basic_info, psych=psych_traits)


@pytest.fixture
def real_memory_item():
    return MemoryItem(
        agent_id="DemoAgent",
        task_id="task_456",
        type="perception",
        content="Bottle line A detected jam; need inspection and clearing.",
        context="line_alert",
        ts=123456.0,
        episodic_id=None,
        source="SensorSystem",
        status="alert",
        layer="WM",
        meta={}
    )

def test_extract_state_features_real_llm(real_profile, real_memory_item):
    llm = DeepSeekLLM()

    state_model = StateModel(profile=real_profile, llm=llm)
    init_state = state_model.init_from_profile()

    print("\n====== Init State ======")
    print(json.dumps(init_state, indent=2))

    new_state = state_model.extract_state_features(real_memory_item)

    print("\n====== Extracted State ======")
    print(json.dumps(new_state.model_dump(), indent=2))

    assert new_state.meta["agent_name"] == "DemoAgent"
    assert new_state.task_context.task_id == "task_456"
    assert new_state.task_context.task_status in ["alert", "active", "paused", None]