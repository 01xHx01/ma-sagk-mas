import os
from agents_modules.memory.semantic_memory import SemanticMemory

# Initialize semantic memory, specify model and persistence directory
memory = SemanticMemory(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    db_path="./faiss_memory_store"
)

# Add a few semantic memories
memory.add("The robot picked an item from Shelf A", {"type": "task", "location": "Shelf A"})
memory.add("Path to Shelf B was blocked by a pallet", {"type": "obstacle", "location": "Shelf B"})
memory.add("Charging station is near the entrance", {"type": "info", "location": "Entrance"})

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
memory2 = SemanticMemory(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    db_path="./faiss_memory_store"
)

results2 = memory2.query("Where is the charging point?", k=2)
for res in results2:
    print(f"[score: {res['score']}] text: {res['text']}, metadata: {res['metadata']}")
