# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Third-Party Packages ==========
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

# ========== Internal Application Modules ==========
from agents_modules.memory.memory_base import MemoryModule
from agents_modules.memory.gate_config_manager import GateConfigManager
from agents_modules.memory.memory_item import EventRecord

# ===================================================================
#                             Initialization
# ===================================================================

# ---------- 1. Initialize MemoryBase ----------
cfg_mgr = GateConfigManager()
mem = MemoryModule(agent_id="robot-A", use_vectors=True)

# ---------- Agent LLM ----------
llm_agent = ChatOpenAI(model="gpt-4o", temperature=0.3)

# ---------- 2. Define LangGraph node ----------
def industrial_agent_node(state):
    task_id = state.get("task_id", "industry-task-001")
    round_id = state.get("round", 0)

    # ---------- Retrieve memory ----------
    context_mem = mem.retrieve_scenario("production scheduling", context="robotics", top_k=2)
    semantic_mem = mem.retrieve_semantic("scheduling conflict", top_k=2)

    # ---------- Prompt ----------
    prompt = (
        f"### Industrial game round {round_id}\n"
        f"Scenario memory:\n{context_mem}\n"
        f"Semantic memory:\n{semantic_mem}\n"
        "Current production scenario: Robot A and Conveyor B have a scheduling conflict.\n"
        "Decide Robot A's action strategy: wait / force execution / request coordination?\n"
        "Return only the action strategy and reasoning."
    )

    # ---------- Call LLM ----------
    response = llm_agent.invoke(prompt)
    action = response.content.strip()

    # ---------- Write to memory ----------
    event = EventRecord(
        task_id=task_id,
        agent_id="robot-A",
        type="agent_action",
        content=action,
        context="robotics",
    )
    mem.write_event(event.model_dump())

    print(f"\n[Agent Decision - Round {round_id}]: {action}")
    return {"round": round_id + 1, "task_id": task_id}

# ===================================================================
#                             LangGraph
# ===================================================================

graph = StateGraph(state_schema=dict)
graph.add_node("industrial_agent", industrial_agent_node)
graph.set_entry_point("industrial_agent")

def continue_loop(state):
    if state["round"] >= 5:
        return END
    else:
        return "industrial_agent"

graph.add_conditional_edges("industrial_agent", continue_loop)
app = graph.compile()

# ===================================================================
#                             Run agent loop
# ===================================================================

initial_state = {"round": 0, "task_id": "industry-task-001"}

print("=== Industrial automation game scenario, Agent Loop started ===")
for state in app.stream(initial_state):
    print(f"\n>>> state: {state}")

# ===================================================================
#                             Additional Memory Ops
# ===================================================================

# ---------- 5. Add dialogue to WM ----------
wm = mem.start_task("industry-task-001")
wm.add_dialogue("human", "Please speed up Conveyor B.")
wm.add_dialogue("agent", "Understood, increasing Conveyor B speed.")

# ---------- 6. Write sensory ----------
mem.write_sensory("Conveyor speed increased by 10%", context="robotics")

# ---------- 7. Drain reflections ----------
reflections = mem.drain_reflections()
print("\n=== Reflections ===")
for r in reflections:
    print("-", r.content)

# ---------- 8. Finalize task (STM → LTM) ----------
print("\n=== Archiving STM → LTM ===")
traj, summary = mem.complete_task("industry-task-001")
print(f"Summary:\n{summary}")

# ---------- 9. Retrieve semantic memory ----------
print("\n=== Semantic Memory Retrieval ===")
sem_res = mem.retrieve_semantic("scheduling strategy")
for r in sem_res:
    print("-", r)

# ---------- 10. Retrieve scenario memory ----------
print("\n=== Scenario Memory Retrieval ===")
scn_res = mem.retrieve_scenario("robot", context="robotics")
for r in scn_res:
    print("-", r)

# ---------- 11. Retrieve procedural memory ----------
print("\n=== Procedural Memory Retrieval ===")
proc_res = mem.retrieve_procedure("tool")
for r in proc_res:
    print("-", r)

# ===================================================================
#                             Hyperparameter tuning
# ===================================================================

mem.tune_hyper_params(lambda_vals=(0.8, 0.9, 0.95), forget_thr=0.85)

# ===================================================================
#                             Save and close
# ===================================================================

mem.save()
mem.close()
print("\nMemory saved and closed.")
