"""
@File: test_scenario_learning_memory$.py
@Author: 10045
@Date: 2025/7/8
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import uuid
import datetime

# ========== Internal Application Modules ==========
from src.agents_modules.memory.memory_item import MemoryItem
from src.agents_modules.memory.unified_scenario_learning_memory import UnifiedScenarioLearningMemory

def main():
    memory = UnifiedScenarioLearningMemory()

    try:
        obs_text = "The robot moved to the assembly area and picked up a tool."
        task_id = str(uuid.uuid4())
        test_item = MemoryItem(
            content=obs_text,
            task_id=task_id,
            agent_id="test-agent",
            type="action",
            tool="pick",
            args={"target": "tool"},
            result="success",
            meta={"uuid": str(uuid.uuid4())},
            ts=datetime.datetime.now().timestamp(),
            context="TestScenario"
        )

        print("Adding observation...")
        observation_uuid = memory.add_observation(test_item, scenario_name="TestScenario")
        print("Observation UUID:", observation_uuid)

        print("Adding triples extracted from text...")
        memory.add(obs_text, scenario_name="TestScenario")

        reflection_text = "The robot successfully completed the assembly preparation task without errors."
        print("Adding reflection...")
        memory.add_reflection(task_id=task_id, text=reflection_text, scenario_name="TestScenario")
        print("Reflection added.")

        query_text = "What did the robot do?"
        print(f"Retrieving similar nodes for query: {query_text}")
        similar_obs = memory.retrieve_similar_observations(query_text, top_k=3)
        print("Similar results:", similar_obs)

        print("Testing RAG query...")
        rag_result = memory.query(task_hint="Where did the robot move to?", k=2)
        print("RAG answer:", rag_result["answer"])

    finally:
        memory.close()
        print("Memory closed.")

if __name__ == "__main__":
    main()

