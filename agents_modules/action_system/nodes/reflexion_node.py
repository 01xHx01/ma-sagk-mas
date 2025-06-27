
# reflexion_node.py

def reflexion_node(memory, cognition_module, step):
    print(f"[ReflexionNode] Running reflexion at step {step}")

    reflections = memory.drain_reflections(max_items=3) if hasattr(memory, "drain_reflections") else []
    
    prompt = "Reflexion on previous actions:\n"
    for r in reflections:
        prompt += f"- {r}\n"

    if not reflections:
        prompt += "- No prior reflections, proceed as normal.\n"

    # Generate reflexion thought
    reflexion_thought = cognition_module.perceive(prompt)
    print(f"[ReflexionNode] Reflexion Thought: {reflexion_thought}")

    # Save to memory
    memory.append_scratchpad(f"[ReflexionNode @ step {step}]: {reflexion_thought}")
    memory.write_event({
        "type": "reflexion_event",
        "step": step,
        "reflexion": reflexion_thought
    })

    # Optionally return updated state (placeholder False)
    reflexion_triggered = "replan" in reflexion_thought.lower()
    return reflexion_triggered
