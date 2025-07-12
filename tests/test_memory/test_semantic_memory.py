# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from datetime import datetime, timezone

# ========== Internal Application Modules ==========
from src.agents_modules.memory.semantic_memory import SemanticMemory
from src.agents_modules.memory.memory_item import EventRecord

# ===================================================================
#                             MAIN
# ===================================================================
def create_event(content, meta):
    return EventRecord(
        task_id="demo_task",
        agent_id="demo_agent",
        type=meta.get("type", "info"),
        content=content,
        context=None,
        tool=None,
        args=None,
        result=None,
        ts=datetime.now(timezone.utc).timestamp(),
        meta=meta
    )

# Initialize semantic memory, specify model and persistence directory
memory = SemanticMemory()

# Add a few semantic memories
memory.add(create_event("The robot picked an item from Shelf A", {"type": "task", "location": "Shelf A"}))
memory.add(create_event("Path to Shelf B was blocked by a pallet", {"type": "obstacle", "location": "Shelf B"}))
memory.add(create_event("Charging station is near the entrance", {"type": "info", "location": "Entrance"}))

# Query: fuzzy matching semantic related information
print("\n--- Query: picking item ---")
results = memory.query("How did the robot pick items?", k=2)
for res in results:
    print(f"[score: {res['score']}] text: {res['text']}, metadata: {res['metadata']}")

# Persistently save the current vector index
memory.flush()
print("\nMemory flushed to disk.")

# Simulate restart: reload and continue using
print("\n--- Reload and query again ---")
memory2 = SemanticMemory()

results2 = memory2.query("Where is the charging point?", k=2)
for res in results2:
    print(f"[score: {res['score']}] text: {res['text']}, metadata: {res['metadata']}")