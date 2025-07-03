# -*- coding: utf-8 -*-
"""
@File: demo_scenario_memory.py
@Author: 10045
@Date: 2025/6/22
@Description: Brief description of this module's purpose.
"""

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Internal Application Modules ==========
from agents_modules.memory.memory_item import EventRecord
from agents_modules.memory.scenario_memory import ScenarioMemory

# ===================================================================
#                             MAIN
# ===================================================================
# Step 1️⃣ Initialize ScenarioMemory
memory = ScenarioMemory()

# Step 2️⃣ Register space (demo_space)
memory.register_space("demo_space")

# Step 3️⃣ Add a single observation
event = EventRecord(
    task_id="task_001",
    agent_id="agent_alpha",
    type="observation",
    content="The sky is blue and the temperature is warm.",
    context="weather_demo",
)
uuid_1 = memory.add(event, semantic_type="demo_space")
print(f"Single observation UUID: {uuid_1}")

# Step 4️⃣ Ingest trace (multiple EventRecords)
trace = [
    EventRecord(
        task_id="task_002",
        agent_id="agent_alpha",
        type="observation",
        content="It started raining in the afternoon.",
        context="weather_demo",
    ),
    EventRecord(
        task_id="task_002",
        agent_id="agent_alpha",
        type="observation",
        content="The temperature dropped by 5 degrees.",
        context="weather_demo",
    ),
]
uuids_trace = memory.ingest_trace(trace, semantic_type="demo_space")
print(f"Trace ingestion UUIDs: {uuids_trace}")

# Step 5️⃣ Ingest context (chunked text)
task_output = (
    [EventRecord(task_id="task_003", agent_id="agent_beta", type="summary", content="", context="weather_demo")],
    """
    This morning the weather was sunny and clear. 
    By noon, clouds started to gather. 
    Around 2pm, there was a light drizzle which became heavier in the late afternoon.
    In the evening, the rain subsided and the clouds dispersed.
    """,
)
uuids_context = memory.ingest_context(task_output, context_label="weather_demo", semantic_type="demo_space")
print(f"Context ingestion UUIDs: {uuids_context}")

# Step 6️⃣ Query
result = memory.query(
    query="What was the weather in the afternoon?",
    context="weather_demo",
    semantic_type="demo_space",
    k=5
)
print(f"Query result: {result}")

# Step 7️⃣ Query with a KG path
result_kg = memory.query_with_kg_path(
    query="Describe the weather change during the day.",
    context="weather_demo",
    semantic_type="demo_space",
    k=5,
    path_hops=2
)
print(f"Query with KG path result: {result_kg}")

# Step 8️⃣ List spaces
spaces = memory.list_spaces()
print(f"Registered spaces: {spaces}")

# Step 9️⃣ Close memory
memory.close()
