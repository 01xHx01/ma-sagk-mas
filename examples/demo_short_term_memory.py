"""
@File: demo_short_term_memory.py
@Author: 10045
@Date: 2025/6/19
@Description : Brief description of this module's purpose.
"""
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import os
import time

# ========== Internal Application Modules ==========
from agents_modules.memory.short_term_memory import ShortTermMemory
from agents_modules.memory.memory_item import EventRecord
from agents_modules.memory.constants import  SHORT_TERM_MEMORY_DEFAULT_CFG

# ===================================================================
#                             MAIN
# ===================================================================

# ========== Construct short term memory ==========
stm = ShortTermMemory(prefix="demo_stm", use_vectors=True)

# ========== Cleaning up Redis test data ==========
print("🚮 Clear Redis demo_stm:* data")
for key in list(stm.r.scan_iter("demo_stm:*")):
    stm.r.delete(key)

# ========== Add Memory ==========
print("\n🧠 Added 3 test memories")
idx_list = []
for i in range(3):
    ev = EventRecord(
        task_id="task_001",
        agent_id="agent_alpha",
        type="note",
        content=f"Memory entry {i+1}: This is a narrative about the development of artificial intelligence.",
    )
    idx = stm.add(ev)
    idx_list.append(idx)
    print(f"✅ Add idx={idx}")

# ========== Query similar records ==========
print("\n🔍 Query: 'artificial intelligence'")
for hit in stm.query("artificial intelligence", k=2):
    print("🔹 Similar content:", hit["text"])

# ========== Update Visit Count ==========
print("\n♻ Update the number of visits to idx =", idx_list[0])
stm.update_access(idx_list[0])

# ========== Conditional migration: forget_score >= 1.0 ==========
print("\n🚪 gate_to_reflection_pool: forget_score ≥ 1.0")
migrated = stm.gate_to_reflection_pool(lambda itm: itm.forget_score() >= 1.0)
for ev in migrated:
    print("🛫 Migrate:", ev.content)

# ========== finalize_task ==========
print("\n📦 finalize_task：task_id = task_001")
traj_items, formatted_prompt = stm.finalize_task("task_001")

print("\n🗂 Trajectory Items:")
for ev in traj_items:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ev.ts))}] {ev.content}")

print("\n📄 LLM-formatted Prompt:")
print(formatted_prompt)

# ========== Add more memory to test forget ==========
print("\n➕ Added 2 extra memories")
for i in range(2):
    ev = EventRecord(
        task_id="task_002",
        agent_id="agent_beta",
        type="note",
        content=f"Extra memory #{i+1}: Application scenarios of machine learning and deep learning.",
    )
    stm.add(ev)

# ========== Execute and forget logic ==========
print("\n🧹 forget(): Delete entries whose forget_score exceeds the threshold")
stm.forget()

# ========== Save vector index ==========
save_path = os.path.join(SHORT_TERM_MEMORY_DEFAULT_CFG['stm_db'])
print(f"\n💾 Save vector indices to: {save_path}")
stm.save_index()

# ========== Loading vector indexes ==========
print(f"\n📂 Load vector indexes: {save_path}")
stm.load_index()

print("\n✅ All functions tested!")
