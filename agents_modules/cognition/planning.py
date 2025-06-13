from typing import List, Dict, Any
from langgraph import Node, Graph

class GraphPlanner:
    """Least-to-most + LangGraph DAG entry placeholder implementation."""
    def __init__(self, llm): self.llm = llm
    def plan(self, agent, goal: str) -> List[Dict[str, Any]]:
        outline = self.llm.predict(f"Decompose goal into tasks: {goal}")
        return [{"task": t.strip()} for t in outline.split("\n") if t.strip()]
    
class LangGraphPlanner:
    """Generate and execute DAG (LangGraph)"""
    def __init__(self, llm): self.llm = llm

    def plan(self, agent, goal:str)->List[Dict[str,Any]]:
        # Call LLM to generate a task list
        tasks = self.llm.predict(f"List ordered atomic tasks for: {goal}").split("\n")
        tasks=[t.strip() for t in tasks if t.strip()]
        # Composition
        g = Graph()
        last=None
        for i,t in enumerate(tasks):
            n=Node(name=f"task_{i}",fn=lambda x: f"Executed {x}")
            g.add_node(n)
            if last: g.add_edge(last, n)
            last=n
        g.compile()
        # 3) Execution
        out = g(goal=goal)
        return [{"task":t,"result":out.get(f"task_{i}")} for i,t in enumerate(tasks)]    
# ===================================================================
# ...
# ===================================================================

# ========== ... ==========

    # ------------------------------------------------------------------ #
    #                       ...                       
    # ------------------------------------------------------------------ #
    
    # ---- ... ----     