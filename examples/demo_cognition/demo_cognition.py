# -*- coding: utf-8 -*-
"""
@File: demo_cognition.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""
from pprint import pprint
import random
from typing import Any, Dict, List, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

from agents_modules.cognition.reasoning import build_reasoner, REASONER_FACTORY
from agents_modules.memory.memory_item import MemoryItem
from config import DEFAULT_COT_PROMPT
from agents_modules.cognition.cognition_base import CognitionBase

# ================================
# State Definition
# ================================
class State(TypedDict, total=False):
    goal: str
    context: Dict[str, Any]
    subtasks: List[Dict[str, Any]]
    current_subtask: Dict[str, Any]
    reasoning: Dict[str, Any]
    action_decision: Dict[str, Any]
    result: Dict[str, Any]
    messages: List[str]
    memory_write_queue: List[MemoryItem]
    llm: Any
    current_reasoner: Any
    context_snips: List[str]
    cognition: Any  # ✅ Added to satisfy static type checker
    done: bool

# ================================
# Nodes
# ================================
def goal_node(state: State) -> State:
    goal = "Reduce unplanned downtime on Packaging Line 3 by 15% within 30 days"
    context = {
        "task_type": "industrial_automation",
        "line": 3,
        "metric": "downtime",
        "target": 0.85,
    }
    state.update(goal=goal, context=context)
    print("\n>>> GOAL <<<\n", goal)
    return state


def planning_node(state: State) -> State:
    cognition = state.get("cognition")
    subtasks = cognition.plan(state["goal"], state["context"])
    print("\n--- Planning Output ---")
    pprint(subtasks)
    state["subtasks"] = subtasks
    return state


def memory_retrieve_node(state: State) -> State:
    state["context_snips"] = [
        "Last shift had a sudden feeder jam.",
        "Vibration trend suggests potential spindle misalignment."
    ]
    print("[MemoryRetrieveNode] Injected context_snips.")
    return state


def reasoning_node(state: State) -> State:
    subtasks = state.get("subtasks", [])
    if not subtasks:
        state["done"] = True
        return state

    current = subtasks.pop(0)
    state["current_subtask"] = current
    observation = "Gearbox X3 vibration 12 mm/s (threshold 10) — trending upwards"

    ctx = {
        "llm": state["llm"],
        "context_snips": state.get("context_snips", []),
        "external": {"subtask": current},
    }

    reasoner = state.get("current_reasoner")
    thought = reasoner.think(observation, ctx)
    action = reasoner.decide(thought, ctx)

    print("[ReasoningNode] Thought:", thought[:80])
    print("[ReasoningNode] Action:", action)

    state["memory_write_queue"].append(
        MemoryItem(
            agent_id="agent-indus",
            task_id="pack-line-3",
            type="thought",
            content=thought,
            layer="STM"
        )
    )

    state["reasoning"] = {"thought": thought, "strategy": reasoner.__class__.__name__}
    state["action_decision"] = action
    return state


def action_node(state: State) -> State:
    action = {
        "type": "adjust_feed_rate",
        "value": -5,
        "target_device": "Line3/MainDrive",
    }
    plc_result = {
        "status": random.choice(["success", "fail"]),
        "latency_ms": random.randint(120, 800),
        "details": f"Executed {action['type']} on {action['target_device']}",
    }
    print("--- Action Result ---")
    pprint(plc_result)
    state.update(result=plc_result)
    return state


def memory_write_node(state: State) -> State:
    for item in state["memory_write_queue"]:
        print(f"[MemoryWriteNode] Writing MemoryItem: {item.content[:50]}...")
    state["memory_write_queue"] = []
    return state


def status_node(state: State) -> State:
    if not state.get("subtasks"):
        print("\n===== All subtasks completed =====")
        state["done"] = True
    else:
        print("\n===== Remaining subtasks, looping =====")
    return state

# ================================
# Graph Construction
# ================================
graph = StateGraph(State)

nodes = {
    "set_goal": goal_node,
    "planning": planning_node,
    "memory_retrieve": memory_retrieve_node,
    "reasoning_step": reasoning_node,
    "perform_action": action_node,
    "memory_write": memory_write_node,
    "status": status_node,
}

for name, fn in nodes.items():
    graph.add_node(name, fn)

edges = [
    ("set_goal", "planning"),
    ("planning", "memory_retrieve"),
    ("memory_retrieve", "reasoning_step"),
    ("reasoning_step", "perform_action"),
    ("perform_action", "memory_write"),
    ("memory_write", "status"),
    ("status", "memory_retrieve"),  # Loop back if subtasks remain
]

for src, dst in edges:
    graph.add_edge(src, dst)

def term_cond(s: State):
    return bool(s.get("done"))

graph.add_conditional_edges("status", term_cond, {True: END, False: "memory_retrieve"})
graph.set_entry_point("set_goal")

compiled = graph.compile()

# ================================
# Main
# ================================
if __name__ == "__main__":
    cognition = CognitionBase(llm=ChatOpenAI(model="gpt-4o-mini", temperature=0.2))
    reasoner_name = "cot"

    state = {
        "messages": [],
        "memory_write_queue": [],
        "llm": ChatOpenAI(model="gpt-4o-mini", temperature=0.2),
        "current_reasoner": build_reasoner(reasoner_name, prompt=DEFAULT_COT_PROMPT),
        "cognition": cognition,
    }

    print(f"\n🚀 Running cognition demo with Reasoner: {reasoner_name}")
    final_state = compiled.invoke(state)

    print("\n>>> FINAL STATE <<<")
    pprint(final_state)

