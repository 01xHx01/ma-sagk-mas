# planning_v2.py

from typing import List, Dict, Any
from langgraph.graph import StateGraph
from .cognition_base import PlanningStrategy

class GraphPlanner(PlanningStrategy):
    """Least-to-most + LangGraph DAG entry — for langgraph >= 0.0.50"""
    def __init__(self, llm):
        self.llm = llm

    def plan(self, cognition, goal: str) -> List[Dict[str, Any]]:
        # 1) LLM decompose goal
        outline = self.llm.predict(f"Decompose goal into tasks: {goal}")
        tasks = [{"task": t.strip()} for t in outline.split("\n") if t.strip()]

        # 2) Build StateGraph DAG
        g = StateGraph(dict)

        def make_task_fn(task_str):
            def task_fn(state: Dict[str, Any]):
                return f"Executed: {task_str}"
            return task_fn

        for i, t in enumerate(tasks):
            g.add_node(f"task_{i}", make_task_fn(t["task"]))

            if i > 0:
                g.add_edge(f"task_{i-1}", f"task_{i}")

        g.set_entry_point("task_0")
        g.set_finish_point(f"task_{len(tasks)-1}")

        # 3) compile() → returns runnable
        runnable = g.compile()

        # 4) execute runnable
        result = runnable.invoke({"goal": goal})

        return [{"task": t["task"], "result": result.get(f"task_{i}")} for i, t in enumerate(tasks)]
