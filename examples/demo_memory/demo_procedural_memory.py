# -*- coding: utf-8 -*-
"""
@File: demo_procedural_memory.py
@Author: 10045
@Date: 2025/6/22
@Description: Brief description of this module's purpose.
"""

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import time

# ========== Internal Application Modules ==========
from agents_modules.memory.memory_item import EventRecord
from agents_modules.memory.procedural_memory import ProceduralMemory

# ===================================================================
#                             MAIN
# ===================================================================
# Step 1️⃣ Initialize ProceduralMemory
memory = ProceduralMemory()

# Step 2️⃣ Add new tool call record (record 1)
event1 = EventRecord(
    task_id="task_100",
    agent_id="agent_tool_user",
    type="tool_call",
    tool="translate",
    args={"source_lang": "en", "target_lang": "fr", "text": "Hello world"},
    result="Bonjour le monde",
    context="demo_tool",
    meta={},
    content="",
    ts=time.time(),
)
memory.add(event1)

# Add another tool call record (record 2)
event2 = EventRecord(
    task_id="task_101",
    agent_id="agent_tool_user",
    type="tool_call",
    tool="summarize",
    args={"text": "This is a long document about AI."},
    result="Summary: AI overview.",
    context="demo_tool",
    meta={},
    content="",
    ts=time.time(),
)
memory.add(event2)

# Step 3️⃣ Query existing records
hits = memory.query(keyword="translate")
print(f"Query 'translate' hits: {hits}")

hits2 = memory.query(keyword="summary")
print(f"Query 'summary' hits: {hits2}")

# Step 4️⃣ Save to disk
memory.save()

# Step 5️⃣ Reload memory (new instance)
memory2 = ProceduralMemory()

# Step 6️⃣ Re-query from new instance
hits_reload = memory2.query(keyword="AI")
print(f"Reloaded query 'AI' hits: {hits_reload}")

# Step 7️⃣ Test duplicate add (should skip)
memory2.add(event1)  # already in memory → should skip
memory2.save()

# Step 8️⃣ Done
print("ProceduralMemory demo complete.")