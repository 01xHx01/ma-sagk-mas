"""
@File: demo_memory_module.py
@Description: Demo showcasing MemoryModule full functionalities.
"""
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import time

# ========== Third-Party Packages ==========
from langgraph.graph import END, StateGraph

# ========== Internal Application Modules ==========
from agents_modules.memory.memory_base import MemoryModule
from agents_modules.memory.memory_item import MemoryItem
from config import ENV

# ===================================================================
#                             MAIN
# ===================================================================
agent_id = "demo_agent"
memory_module = MemoryModule(agent_id=agent_id, use_vectors=False)

graph = StateGraph(dict)          # 全新 graph

# -------- 节点 --------
def entry_node(state: dict) -> dict:
    cmd = state.get("command", "").lower()
    state["next"] = (
        "dialogue"   if "dialogue"   in cmd else
        "scratch"    if "scratch"    in cmd else
        "perception" if "perceive"   in cmd else
        "query"      if "query"      in cmd else
        "config"     if "config"     in cmd else
        "exit"
    )
    return state

def dialogue_node(state: dict) -> dict:
    memory_module.add_dialogue(
        state.get("task_id", "task"),
        "user",
        state.get("content", "")
    )
    state["message"] = "dialogue ok"
    state["next"] = "route"
    return state

def scratch_node(state: dict) -> dict:
    memory_module.add_scratch(
        state.get("task_id", "task"),
        state.get("content", "")
    )
    state["message"] = "scratch ok"
    state["next"] = "route"
    return state

def perception_node(state: dict) -> dict:
    itm = MemoryItem(
        agent_id=agent_id,
        task_id=state.get("task_id", "task"),
        type="perception",
        content=state.get("content", "")
    )
    memory_module.add_perception(itm.task_id, itm)
    state["message"] = "perception ok"
    state["next"] = "route"
    return state

def route_node(state: dict) -> dict:
    # auto_reflect 决定是否去 reflection
    state["next"] = "reflection" if state.get("auto_reflect") else "exit"
    return state

def reflection_node(state: dict) -> dict:
    n = len(memory_module.drain_reflections())
    state["message"] = f"reflected {n}"
    state["next"] = "exit"
    return state

def query_node(state: dict) -> dict:
    res = memory_module.query_semantic(state.get("query", ""))
    state["message"] = f"query {res}"
    state["next"] = "exit"
    return state

def config_node(state: dict) -> dict:
    memory_module.tune_hyper_params(lambda_vals=(0.02,1,0.1))
    state["message"] = "config ok"
    state["next"] = "exit"
    return state

def exit_node(state: dict) -> dict:
    state["final"] = state.get("message", "")
    return state

# -------- 构图 --------
graph.add_node("entry", entry_node)
graph.add_node("dialogue", dialogue_node)
graph.add_node("scratch", scratch_node)
graph.add_node("perception", perception_node)
graph.add_node("query", query_node)
graph.add_node("route", route_node)
graph.add_node("reflection", reflection_node)
graph.add_node("config", config_node)
graph.add_node("exit", exit_node)

graph.set_entry_point("entry")

def decide(state: dict) -> str:
    return state["next"]

graph.add_conditional_edges(
    "entry",
    decide,
    {"dialogue":"dialogue","scratch":"scratch","perception":"perception",
     "query":"query","config":"config","exit":"exit"}
)
graph.add_conditional_edges("dialogue",   decide, {"route":"route"})
graph.add_conditional_edges("scratch",    decide, {"route":"route"})
graph.add_conditional_edges("perception", decide, {"route":"route"})
graph.add_conditional_edges("route",      decide, {"reflection":"reflection","exit":"exit"})
graph.add_conditional_edges("query",      decide, {"exit":"exit"})
graph.add_conditional_edges("config",     decide, {"exit":"exit"})
graph.add_conditional_edges("reflection", decide, {"exit":"exit"})
graph.add_edge("exit", END)

demo_graph = graph.compile()

if __name__ == "__main__":
    input_state = {
        "command": "Add dialogue",
        "content": "Robot arm alignment complete.",
        "task_id": "task_001",
        "auto_reflect": True
    }
    out = demo_graph.invoke(input_state)
    print(out["final"])
