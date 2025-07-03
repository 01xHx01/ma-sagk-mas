"""
@File: world_model_lifecycle$.py
@Author: 10045
@Date: 2025/6/23
@Description: LangGraph nodes and graph compilation for WorldModelBase integration.
"""
# -*- coding: utf-8 -*-
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Third-Party Packages ==========
from langgraph.graph import StateGraph, END

# ========== Internal Application Modules ==========
from .state_model import StateSchema

# ===================================================================
#                             CLASS: WorldModelLifecycle
# ===================================================================

# ========== perception_node ==========
def perception_node(state):
    memory_item = state["memory_item"]
    state["abstract_state"] = memory_item
    print("👁️ [perception_node] Extracted abstract state.")
    return state

# ========== state_update_node ==========
def state_update_node(state):
    abstract_state = state["abstract_state"]
    updated_state = state["lifecycle"].world_model.update_state(abstract_state)
    state["current_state"] = updated_state.model_dump()
    print("✅ [state_update_node] Updated state model.")
    return state

# ========== transition_node ==========
def transition_node(state):
    lifecycle = state["lifecycle"]
    current_state = state["current_state"]
    action = "auto_inferred_action"  # 示例，后期可根据任务逻辑动态推导
    target_state = current_state

    lifecycle.world_model.update_transition(
        source_state=current_state,
        action=action,
        target_state=target_state,
        reward=1.0,
        probability=1.0
    )
    print("🔀 [transition_node] Recorded transition.")
    state["action"] = action
    return state

# ========== feedback_node ==========
def feedback_node(state):
    feedback_data = {
        "error": "scanner_fault",
        "severity": "high"
    }
    state["feedback_data"] = feedback_data
    print("💬 [feedback_node] Collected feedback data.")
    return state

# ========== cognition_node ==========
def cognition_node(state):
    cognition = state["cognition_module"]
    history_summary = "Dummy history summary for now"
    feedback_data = state["feedback_data"]
    reflection = cognition.generate_reflection(history_summary, feedback_data)
    state["cognition_reflection"] = reflection
    print("🧠 [cognition_node] Generated cognition reflection.")
    return state

# ========== correction_node ==========
def correction_node(state):
    lifecycle = state["lifecycle"]
    correction_model = lifecycle.world_model.correction_model
    failed_action = state.get("action", "unknown_action")
    feedback_data = state["feedback_data"]

    correction_model.apply_feedback(
        failed_action=failed_action,
        feedback_data=feedback_data,
        cognition_reflection=state["cognition_reflection"]
    )
    print("🔧 [correction_node] Applied cognition-driven correction.")
    return state

# ========== memory_save_node ==========
def memory_save_node(state):
    lifecycle = state["lifecycle"]
    memory_adapter = lifecycle.memory_adapter
    current_state = state["current_state"]
    task_id = current_state.get("task_context", {}).get("task_id", "unknown_task")

    memory_adapter.save_state(current_state, task_id=task_id)
    print("💾 [memory_save_node] Saved state to MemoryBase.")
    return state

# ========== Compile Graph ==========
graph = StateGraph()

graph.add_node("perception", perception_node)
graph.add_node("state_update", state_update_node)
graph.add_node("transition", transition_node)
graph.add_node("feedback", feedback_node)
graph.add_node("cognition", cognition_node)
graph.add_node("correction", correction_node)
graph.add_node("memory_save", memory_save_node)

graph.set_entry_point("perception")
graph.add_edge("perception", "state_update")
graph.add_edge("state_update", "transition")
graph.add_edge("transition", "feedback")
graph.add_edge("feedback", "cognition")
graph.add_edge("cognition", "correction")
graph.add_edge("correction", "memory_save")
graph.add_edge("memory_save", END)

compiled_graph = graph.compile()
