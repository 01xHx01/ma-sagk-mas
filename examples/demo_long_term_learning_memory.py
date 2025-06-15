from agents_modules.memory.long_term_learning_memory import LongTermLearningMemory
from langchain.agents import Tool, initialize_agent
from langchain.agents import AgentType
from langchain_openai import ChatOpenAI
from datetime import datetime, timezone
import networkx as nx

# --- Initialize the memory system ---
memory = LongTermLearningMemory(index_name="reflection-logistics")

# --- Warehouse Map (Example) ---
warehouse = nx.Graph()
warehouse.add_edges_from([
    ("Entrance", "A1"), ("A1", "A2"), ("A2", "B1"),
    ("B1", "B2"), ("B2", "Shelf_X"), ("Entrance", "B2"),
])

# --- Tool: Path planning function ---
def plan_path(task_id: str, start: str, goal: str) -> str:
    if start not in warehouse or goal not in warehouse:
        return f"Error: '{start}' or '{goal}' not in warehouse map."
    # 1. Check past reflection tips
    hints = memory.query(task_hint=f"path from {start} to {goal}", k=3)
    # 2. Get tips from historical experience
    history = "\n".join(f"- {h['text']}" for h in hints)
    prompt = (
        f"Plan a route in the warehouse from {start} to {goal}.\n"
        f"Previous experiences:\n{history}\n"
        "Use shortest path and list steps."
    )
    # 3. Perform a ReAct search (graph-based)
    try:
        path = nx.shortest_path(warehouse, source=start, target=goal)
    except nx.NodeNotFound as e:
        return f"Error: path not found: {e}"
    except Exception as e:
        return f"Unexpected error in path planning: {e}"

    steps = " → ".join(path)
    # 4. Stores the current reflection
    memory.add_reflection(
        task_id,
        f"Planned path from {start} to {goal}: {steps} at {datetime.now(timezone.utc).isoformat()}"
    )
    return steps

# --- Packaged as LangChain Tool ---
path_tool = Tool(
    name="plan_path",
    func=lambda x: plan_path("logistics_task", *x.split(",")),
    description="Plan the path in warehouse; input format 'Entrance,Shelf_X'"
)

# --- Create Agent ---
llm = ChatOpenAI(model="gpt-4o", temperature=0)
agent = initialize_agent(
    tools=[path_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)

# --- Run Agent Demo ---
response = agent.invoke("I need to pick an item from Shelf_X. What's the path?")
print(response)

# --- Close ---
memory.close()
