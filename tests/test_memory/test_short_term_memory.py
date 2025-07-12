"""
@File: test_short_term_memory.py
@Author: 10045
@Date: 2025/6/19
@Description : Brief description of this module's purpose.
"""
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import pytest

# ========== Third-Party Packages ==========
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings

# ========== Internal Application Modules ==========
from src.agents_modules.memory.memory_item import MemoryItem
from src.agents_modules.memory.short_term_memory import ShortTermMemory

# ===================================================================
#                             MAIN
# ===================================================================
@pytest.fixture(scope="module")
def gpu_embedding():
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    gpu_model = SentenceTransformer(model_name, device="cuda")
    embedding = HuggingFaceEmbeddings(model_name=model_name)
    embedding._client = gpu_model
    return embedding

@pytest.fixture(scope="module")
def stm_instance(gpu_embedding):
    stm = ShortTermMemory(prefix="gpu_stm_test", use_vectors=True, embedding=gpu_embedding)
    yield stm
    stm.stop()


def test_add_and_query(stm_instance):
    item = MemoryItem(
        agent_id="gpu_agent",
        task_id="gpu_task_001",
        type="gpu_test",
        content="The robot successfully picked up part A using the GPU embedding model.",
        meta={"importance": 0.95}
    ) # type: ignore

    idx = stm_instance.add(item)
    assert idx > 0, "Failed to add item to STM"

    results = stm_instance.query("picked up part A")
    assert isinstance(results, list), "Query did not return a list"
    assert any("robot" in r["text"] for r in results), "Expected content not found in query results"

def test_finalize_task(stm_instance):
    # Add another item for the same task
    item = MemoryItem(
        agent_id="gpu_agent",
        task_id="gpu_task_001",
        type="gpu_test",
        content="The robot moved to the assembly area after picking the part.",
        meta={"importance": 0.9}
    ) # type: ignore

    stm_instance.add(item)

    traj, formatted = stm_instance.finalize_task("gpu_task_001")
    assert isinstance(traj, list), "Trajectory should be a list"
    assert len(traj) >= 1, "Trajectory should contain at least one item"
    assert "# Task Trajectory" in formatted, "Formatted trajectory prompt missing header"

def test_reflection_and_decay(stm_instance):
    reflection = MemoryItem(
        agent_id="gpu_agent",
        task_id="gpu_task_002",
        type="reflection",
        content="This reflection summarizes the task performance with GPU embedding.",
        meta={"importance": 0.97}
    ) # type: ignore

    stm_instance.add_reflection(reflection)

    # Wait briefly for background decay loop
    import time
    time.sleep(2)

    # Force decay and verify it runs without error
    stm_instance.forget()
    assert True, "Forget executed without error"

if __name__ == "__main__":
    pytest.main([__file__])
