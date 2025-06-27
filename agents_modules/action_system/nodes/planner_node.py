
# planner_node.py

def planner_node(planner, cognition_module, memory, goal):
    print(f"[PlannerNode] Planning for goal: {goal}")
    plan = planner.plan(cognition_module, goal)

    memory.append_scratchpad(f"[PlannerNode] Generated plan: {plan}")
    memory.write_event({
        "type": "planner_event",
        "goal": goal,
        "plan": plan
    })

    return plan
