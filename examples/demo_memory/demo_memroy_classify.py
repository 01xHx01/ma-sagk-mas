import time
from agents_modules.memory.memory_base import MemoryModule
from agents_modules.memory.gate_config_manager import ConfigManager

cfg_mgr = ConfigManager()
mem = MemoryModule(cfg_mgr)

test_events = [
    {
        "type": "observation",
        "content": "The robot arm successfully placed the item on the shelf.",
        "context": "task:placing",
        "ts": time.time()
    },
    {
        "type": "tool_call",
        "tool": "search_manual",
        "args": {"query": "How to reset the control module"},
        "result": "Hold button 5s then press OK",
        "ts": time.time()
    },
    {
        "type": "fact",
        "content": "Each robot can carry up to 20kg.",
        "ts": time.time()
    },
    {
        "type": "reflection",
        "payload": {
            "task_type": "assembly",
            "suggestion": "Avoid over-tightening the screws.",
            "level": "caution"
        },
        "ts": time.time()
    },
]

for i, evt in enumerate(test_events):
    print(f"\n=== Test Event {i+1} ===")
    print("Input:", evt)
    mem.write_event(evt)

print("\n--- Memory State ---")
state = mem.get_state()
for k, v in state.items():
    print(f"{k}: {v}")

print("\n--- Semantic Retrieval (query: 'robot') ---")
for hit in mem.retrieve_semantic("robot"):
    print("•", hit)

print("\n--- Scenario Retrieval (query: 'shelf') ---")
print("Registered spaces:", mem.scenario.list_spaces())
for space in mem.scenario.list_spaces():
    res = mem.scenario.query(query="shelf", context="task:placing", semantic_type=space, k=3)
    print(space, res.get("context_chunks"))

for hit in mem.retrieve_scenario("shelf", context="task:placing"):
    print("•", hit)

print("\n--- Procedural Retrieval (query: 'reset') ---")
for hit in mem.retrieve_procedure("reset"):
    print("•", hit)

mem.save()
mem.close()
