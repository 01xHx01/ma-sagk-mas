"""
@File: test_phi2$.py
@Author: 10045
@Date: 2025/7/6
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================
from typing import Dict, Any
import json
from utils.phi2_encoder import call_phi2
from src.agents_modules.memory.memory_item import MemoryItem

# ===================================================================
#                             ENRICH NODE
# ===================================================================
def enrich_node(
        state: Dict[str, Any],
        stm=None,
        agent_profile=None,
        world_state=None,
        task_context=None
):
    mi = state.get("perception_item")
    if not mi:
        print("[Enrich Node] No perception_item found, skipping enrichment.")
        return state

    meta = mi.meta

    prompt = (
        'Please strictly return the following JSON format (no extra text):\n'
        f'Text: "{mi.content}"\n'
        "Return format:\n"
        "{\n"
        ' "redundancy": float,\n'
        ' "scarcity": float,\n'
        ' "transfer": float,\n'
        ' "importance": float,\n'
        ' "relevance": float,\n'
        ' "entities": [string],\n'
        ' "intent": string\n'
        "}"
    )

    try:
        phi_output = call_phi2(prompt)
        phi_output_trimmed = phi_output.split("}", 1)[0] + "}"
        meta_data = json.loads(phi_output_trimmed)
        meta.update(meta_data)
        print("[Enrich Node] ✅ Meta fields set from Phi-2.")
    except Exception as e:
        print(f"[Enrich Node] ⚠️ Phi-2 fallback, error: {e}")
        meta.setdefault("redundancy", 0.0)
        meta.setdefault("scarcity", 1.0)
        meta.setdefault("transfer", 1.0)
        meta.setdefault("importance", 0.5)
        meta.setdefault("relevance", 0.5)
        meta.setdefault("entities", [])
        meta.setdefault("intent", "")

    mi.update_item_scores()
    state["perception_item"] = mi

    print(f"[Enrich Node] Final meta: {meta}")
    print(f"[Enrich Node] Updated scores: "
          f"quality={mi.quality_score}, value={mi.value_score}, "
          f"relevance={mi.relevance_score}, forget={mi.forget_score}, retain={mi.retain_score}")

    return state

# ===================================================================
#                             MAIN
# ===================================================================
mi = MemoryItem(
    agent_id="central_agent",
    task_id="task_001",
    type="feedback",
    content="Critical error encountered during calibration sequence, immediate stop required.",
    meta={"task_id": "task_001"}
)

state = {
    "perception_item": mi
}

print("🚀 Before enrichment:")
print(f"Meta: {mi.meta}")

state = enrich_node(state)

enriched_mi = state["perception_item"]

print("\n✅ After enrichment:")
print(f"Meta: {enriched_mi.meta}")
print(f"Scores → Quality: {enriched_mi.quality_score}, "
      f"Value: {enriched_mi.value_score}, "
      f"Relevance: {enriched_mi.relevance_score}, "
      f"Forget: {enriched_mi.forget_score}, "
      f"Retain: {enriched_mi.retain_score}")

print("\n🧪 Testing Phi-2 prompt generation directly:")
test_prompt = (
    'Please strictly return the following JSON format (no extra text):\n'
    f'Text: "{enriched_mi.content}"\n'
    "Return format:\n"
    "{\n"
    ' "redundancy": float,\n'
    ' "scarcity": float,\n'
    ' "transfer": float,\n'
    ' "importance": float,\n'
    ' "relevance": float,\n'
    ' "entities": [string],\n'
    ' "intent": string\n'
    "}"
)
phi_output = call_phi2(test_prompt)
phi_output_trimmed = phi_output.split("}", 1)[0] + "}"
print(f"Generated JSON:\n{phi_output_trimmed}")