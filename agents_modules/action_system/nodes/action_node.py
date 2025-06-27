
# action_node.py

def action_node(
        action_step,
        cognition_module,
        memory,
        world_model,
        transition_model,
        correction_model
):
    print(f"[ActionNode] Executing action: {action_step}")

    # Simulate cognition process
    thought = cognition_module.perceive(f"Executing: {action_step}")
    print(f"[ActionNode] Thought: {thought}")

    # Simulate action execution result
    result = {"success": True, "output": f"Executed {action_step}"}

    # Update Memory
    memory.append_scratchpad(f"[ActionNode] {action_step}: {result}")
    memory.write_event({
        "type": "action_feedback",
        "action": action_step,
        "result": result
    })

    # Update WorldModel
    feedback = {"action_result": result}
    world_model.update_state(feedback)

    # Record transition if model present
    if transition_model:
        state_now = world_model.get_state() if hasattr(world_model, "get_state") else {}
        transition_model.record_transition(
            state=state_now,
            action=action_step,
            next_state=state_now  # fake, as placeholder
        )

    # Correction if failed (simulate always success)
    if not result["success"] and correction_model:
        correction_model.apply_feedback(action_step, result)

    return result
