"""
@File: test_scenario_registry$.py
@Author: 10045
@Date: 2025/7/12
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
import os
import tempfile

# ========== Internal Application Modules ==========
from utils.scenario_registry import ScenarioRegistry, _generate_scenario_name_via_llm, _llm_is_same
from utils.deepseek_llm import DeepSeekLLM

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
llm = DeepSeekLLM()

from logs.logging_config import setup_logging

setup_logging()
# ===================================================================
#                             MAIN
# ===================================================================
def test_generate_scenario_name_via_real_llm():
    desc = "Assemble robot arm on production line"
    name = _generate_scenario_name_via_llm(llm, desc)
    assert isinstance(name, str)
    assert "_" in name
    print(f"Generated scenario name: {name}")

def test_llm_is_same_real_llm():
    result = _llm_is_same(llm, "robot_arm", "assemble_robot_arm")
    assert result in [True, False, None]
    print(f"LLM similarity result: {result}")

def test_registry_canonicalise_with_real_llm():
    tmp_file = tempfile.NamedTemporaryFile(delete=False)
    tmp_file.close()

    registry = ScenarioRegistry(path=tmp_file.name, llm=llm)
    registry.data = {}

    name = registry.canonicalise("New scenario to test DeepSeek LLM")
    assert name in registry.data

    with open(tmp_file.name, "r", encoding="utf-8") as f:
        data = json.load(f)
        assert name in data

    print(f"Canonicalised scenario name: {name}")

    os.unlink(tmp_file.name)

def test_listener_with_real_llm():
    tmp_file = tempfile.NamedTemporaryFile(delete=False)
    tmp_file.close()

    registry = ScenarioRegistry(path=tmp_file.name, llm=llm)
    registry.data = {}

    called = []

    def listener(name):
        called.append(name)

    registry.register_listener(listener)
    new_name = registry.canonicalise("Listener test scenario")

    assert called
    assert called[0] == new_name
    print(f"Listener called with: {called[0]}")

    os.unlink(tmp_file.name)