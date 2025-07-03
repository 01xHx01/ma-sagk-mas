"""
reasoning_demo_langgraph.py

Demonstration for all Reasoner types using LangGraph,
shared LLM instance, and unified MemoryItem format.
"""

from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph
from agents_modules.memory.memory_item import MemoryItem
from agents_modules.cognition.reasoning import build_reasoner, REASONER_FACTORY
from config import DEFAULT_COT_PROMPT

# ================================
# State type definition
# ================================
State = Dict[str, Any]
# Example keys:
#   messages: List[str]
#   context_snips: List[str]
#   memory_write_queue: List[MemoryItem]
#   llm: BaseLLM
#   current_reasoner: ReasoningStrategy
#   observation: str

# ================================
# Memory Retrieve Node
# ================================
def memory_retrieve_node(state: State) -> State:
    # In a real system, you would query MemoryModule here.
    state["context_snips"] = [
        "This is a prior observation snippet.",
        "Important fact about optics."
    ]
    print("[MemoryRetrieveNode] Injected context_snips.")
    return state

# ================================
# Memory Write Node
# ================================
def memory_write_node(state: State) -> State:
    for item in state["memory_write_queue"]:
        print(f"[MemoryWriteNode] Writing MemoryItem: {item.content[:50]}...")
    state["memory_write_queue"] = []  # Clear the write queue
    return state

# ================================
# Reasoning Node
# ================================
def reasoning_node(state: State) -> State:
    reasoner = state["current_reasoner"]
    observation = state.get("observation", "")

    ctx = {
        "llm": state["llm"],
        "context_snips": state.get("context_snips", []),
        "external": {},
    }

    thought = reasoner.think(observation, ctx)

    if hasattr(thought, "content"):
        thought_text = thought.content
    elif isinstance(thought, dict):
        thought_text = thought.get("output") or thought.get("text") or str(thought)
    else:
        thought_text = thought

    action = reasoner.decide(thought, ctx)

    print(f"[ReasoningNode] Thought: {thought_text[:80]}")
    print(f"[ReasoningNode] Action: {action}")

    state["memory_write_queue"].append(
        MemoryItem(
            agent_id="demo_agent",
            task_id="demo_task",
            type="thought",
            content=thought_text,
            layer="STM"
        )
    )
    state["messages"].append(thought_text)
    state["scratch"] = {"action": action}
    return state

# ================================
# Build LangGraph
# ================================
def build_reasoning_graph(reasoner_name: str, llm: Any) -> StateGraph:
    g = StateGraph(State)

    g.add_node("memory_retrieve", memory_retrieve_node)
    g.add_node("reasoning", reasoning_node)
    g.add_node("memory_write", memory_write_node)

    g.add_edge("memory_retrieve", "reasoning")
    g.add_edge("reasoning", "memory_write")

    g.set_entry_point("memory_retrieve")
    g.set_finish_point("memory_write")

    return g

# ================================
# Main Entry
# ================================
if __name__ == "__main__":
    # Setup LLM singleton instance
    llm = ChatOpenAI(model="gpt-4o", temperature=0.2)

    # List all registered reasoners in REASONER_FACTORY
    available_reasoners = list(REASONER_FACTORY.keys())
    print(f"Available reasoners: {available_reasoners}")

    # You can loop over all reasoners to demonstrate each
    for reasoner_name in available_reasoners:
        print(f"\n🚀 Running demo with reasoner: {reasoner_name}")

        # Build graph
        graph = build_reasoning_graph(reasoner_name, llm)

        # Initialize state
        initial_state = {
            "messages": [],
            "memory_write_queue": [],
            "llm": llm,
            "current_reasoner": build_reasoner(reasoner_name, prompt=DEFAULT_COT_PROMPT),
            "observation": "Explain why the sky appears blue during the day.",
        }

        # Compile and run
        runnable = graph.compile()
        final_state = runnable.invoke(initial_state)

        print(f"✅ Demo finished for {reasoner_name}. Final Messages:")
        print(final_state["messages"])
        print("-" * 80)
