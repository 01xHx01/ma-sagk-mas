# ===================================================================
#                             IMPORTS
# ===================================================================
from agents_modules.memory.working_memory import WorkingMemory
from agents_modules.memory.short_term_memory import ShortTermMemory

# ===================================================================
#                             INITIALIZATION
# ===================================================================

# ========== Initializing STM ==========
stm = ShortTermMemory(
    prefix="wm_stm_demo",
    use_vectors=True,
    ttl_seconds=600,
    reflection_queue="mas:shared_reflection"
)

# ========== Initializing WM ==========
wm = WorkingMemory(
    agent_id="agent001",
    session_id="test_session_123",
    stm=stm,
)

# ===================================================================
#                             MAIN
# ===================================================================

# ========== Step 1: Add user message ==========
wm.add_dialogue(role="human", content="Hello, how is the weather today?")

# ========== Step 2: Add AI reply ==========
wm.add_dialogue(role="ai", content="Today is a sunny day with a temperature around 25 degrees.")

# ========== tep 3: Add Scratchpad ==========
wm.add_scratchpad("The weather API query was successful.")

# ========== Step 4: Get Scratchpad ==========
scratchpad_list = wm.get_scratchpad()
print("Scratchpad Content:", scratchpad_list)

# ========== Step 5: Get history window ==========
history_str = wm.get_history()
print("Window History:", history_str)

# ========== Step 6: Save context ==========
wm.save_context(
    inputs={"input": "How is the weather today?"},
    outputs={"output": "Today is a sunny day with a temperature around 25 degrees."}
)

# ========== Step 7: Dump ==========
wm.dump_to_file()

# ========== Step 8: Clear history ==========
wm.clear()

# ========== Step 9: Restore ==========
wm.restore_from_file()
restored_history = wm.get_history()
print("History after recovery:", restored_history)

