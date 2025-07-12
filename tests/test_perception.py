"""
@File: test_perception$.py
@Author: 10045
@Date: 2025/7/4
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import time

# ========== Internal Application Modules ==========
from src.agents_modules.perception.perception import PerceptionModule
from src.agents_modules.memory.memory_item import MemoryItem

# ===================================================================
#                             MAIN
# ===================================================================
def test_perception_full_fields():
    pm = PerceptionModule()

    example_input = (
        "Robot arm R2 performed tool_call using arm.move_to with args {\"x\": 10, \"y\": 20}. "
        "Task ID: TSK_2025. Status: success. Entity: part_5678. "
        "Result: operation completed. Context: alignment_phase. Source: sensor_42."
    )
    raw = {
        "input": example_input,
        "custom_tag": "full_test_case",
        "importance": 0.95,
        "relevance": 0.9,
    }

    result = pm(raw)
    events = result["events"]
    assert len(events) == 1

    mem: MemoryItem = events[0]
    print("===== MemoryItem (All Fields) =====")
    print("msg_role :", mem.msg_role)
    print("agent_id :", mem.agent_id)
    print("task_id :", mem.task_id)
    print("type :", mem.type)
    print("content :", mem.content)
    print("source :", mem.source)
    print("tool :", mem.tool)
    print("args :", mem.args)
    print("result :", mem.result)
    print("status :", mem.status)
    print("entity :", mem.entity)
    print("context :", mem.context)
    print("meta :", mem.meta)
    print("ts :", time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mem.ts)))

    assert "custom_tag" in mem.meta
    assert "importance" in mem.meta
    assert "relevance" in mem.meta

    assert mem.task_id == "TSK_2025"
    assert mem.status == "success"
    assert mem.entity == "part_5678"
    assert mem.source == "sensor_42"
    assert mem.tool == "arm.move_to"
    assert isinstance(mem.args, dict)

    print("✅ All assertions passed.")

if __name__ == "__main__":
    test_perception_full_fields()
