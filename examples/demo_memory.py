"""
@File: demo_memory_module.py
@Description: Demo showcasing MemoryModule full functionalities.
"""
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========

# ========== Third-Party Packages ==========
from langgraph.graph import END, StateGraph, START
from langchain_openai import ChatOpenAI

# ========== Internal Application Modules ==========
from src.agents_modules.memory.memory_base import MemoryModule
from src.agents_modules.memory.memory_item import MemoryItem
from src.agents_modules.profiling import Profile

# ===================================================================
#                             MAIN
# ===================================================================
llm = ChatOpenAI(model="gpt-4o")

# Create agent profile
profile = Profile.default()

# Initialize MemoryModule
memory = MemoryModule(profile=profile, llm=llm,use_vectors=True)

# Define LangGraph state graph
graph = StateGraph(dict)

# Node 1: Initialization
def init_node(state):
    print("✅ MemoryModule initialized and configuration loaded.")
    memory.init_filter()
    return state

graph.add_node("Init", init_node)

# Node 2: Dialogue Input
def dialogue_node(state):
    task_id = "assembly_task_001"
    memory.add_dialogue(task_id, role="user", content="Please start assembling the robotic arm.")
    memory.add_scratch(task_id, content="Double-check all joint alignments before final torque.")
    print("✅ Dialogue and scratchpad added.")
    return {"task_id": task_id}

graph.add_node("Dialogue", dialogue_node)

# Node 3: Short-Term Memory Perception
def stm_node(state):
    perception_item = MemoryItem(
        agent_id="AgentA",
        task_id=state["task_id"],
        type="sensor_feedback",
        content="Sensor indicates all bolts are pre-installed and aligned.",
        meta={"importance": 0.95}
    )
    memory.add_to_stm(perception_item)
    print("✅ Perception added to STM.")
    return state

graph.add_node("STM", stm_node)

# Node 4: Reflection and Migration
def ltm_node(state):
    reflections = memory.drain_reflections()
    print(f"✅ {len(reflections)} reflections migrated to LTM (semantic & scenario).")
    return state

graph.add_node("LTM", ltm_node)

# Node 5: Procedure Handling
def procedure_node(state):
    procedure_meta = {
        "name": "RoboticArmAssembly",
        "goal": "Assemble the main robotic arm structure",
        "agent_id": "AgentA",
        "task_id": "proc_task_001",
        "context": "factory_assembly"
    }
    steps = [
        {"name": "Step1", "description": "Pick up arm base and position on the workbench.", "tool": "robotic_gripper"},
        {"name": "Step2", "description": "Attach joint A to the base and secure with bolts."},
        {"name": "Step3", "description": "Connect motor wires and verify signal integrity."}
    ]
    proc_id = memory.add_to_procedural(procedure_meta, steps)
    print(f"✅ Procedure added: {proc_id}")

    # Evolve procedure
    updated_meta = procedure_meta.copy()
    updated_meta["name"] = "RoboticArmAssemblyV2"
    updated_meta["goal"] = "Enhanced assembly with torque verification"
    new_steps = steps + [{"name": "Step4", "description": "Perform torque verification on all joints."}]
    memory.evolve_procedure("RoboticArmAssembly", updated_meta, new_steps)
    print("✅ Procedure evolved.")

    # Query and recommend
    results = memory.query_procedure("arm assembly", top_k=2)
    print(f"✅ Queried procedures: {results}")

    recommendations = memory.recommend_next_procedures("RoboticArmAssembly", top_k=2)
    print(f"✅ Recommended next procedures: {recommendations}")

    return state

graph.add_node("Procedure", procedure_node)

# Node 6: Knowledge Queries
def query_node(state):
    semantic_results = memory.query_semantic("arm assembly", top_k=2)
    qdrant_results = memory.query_semantic_qdrant("joint verification", top_k=2)
    scenario_results = memory.query_scenario_learning("How to verify robotic arm joints?", k=2)
    similar_obs = memory.retrieve_similar_observations("Check bolts", k=2)

    print("✅ Semantic search results:", semantic_results)
    print("✅ Qdrant search results:", qdrant_results)
    print("✅ Scenario learning results:", scenario_results)
    print("✅ Similar observations:", similar_obs)

    return state

graph.add_node("Query", query_node)

# Node 7: Context Adjustment
def adjust_node(state):
    memory.adjust_by_context(llm=None, context_desc="High-precision robotic assembly in cleanroom environment", context_label="CleanroomAssembly")
    print("✅ Memory context adjusted for cleanroom scenario.")
    return state

graph.add_node("Adjust", adjust_node)

# Node 8: Shutdown and Save
def shutdown_node(state):
    memory.shutdown()
    print("✅ Memory module saved and shutdown completed.")
    return state

graph.add_node("Shutdown", shutdown_node)

# Define graph transitions
graph.add_edge(START, "Init")
graph.add_edge("Init", "Dialogue")
graph.add_edge("Dialogue", "STM")
graph.add_edge("STM", "LTM")
graph.add_edge("LTM", "Procedure")
graph.add_edge("Procedure", "Query")
graph.add_edge("Query", "Adjust")
graph.add_edge("Adjust", "Shutdown")
graph.add_edge("Shutdown", END)

# Compile and run
flow = graph.compile()
flow.invoke({})