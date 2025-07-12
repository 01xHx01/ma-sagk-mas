"""
@File: test_minilm$.py
@Author: 10045
@Date: 2025/7/6
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from typing import Dict, Any

# ========== Third-Party Packages ==========
import torch

# ========== Internal Application Modules ==========
from utils.minilm_encoder import encode_text
from src.agents_modules.memory.memory_item import MemoryItem

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
def enrich_node(
        state: Dict[str, Any],
        stm=None,
        agent_profile=None,
        world_state=None,
        task_context=None
):
    """
    Enrich perception_item using MiniLM embeddings + heuristic fallback.
    """
    mi = state.get("perception_item")
    if not mi:
        print("[Enrich Node] No perception_item found, skipping enrichment.")
        return state

    meta = mi.meta

    try:
        embedding = encode_text(mi.content)
        embedding_norm = torch.norm(embedding, p=2, dim=1, keepdim=True)
        normalized_embedding = embedding / embedding_norm
        print(f"[Enrich Node] ✅ MiniLM embedding shape: {embedding.shape}")
    except Exception as e:
        print(f"[Enrich Node] ⚠️ MiniLM encoding failed: {e}")
        embedding = torch.zeros(1, 384)  # fallback embedding

    # ========== redundancy ==========
    redundancy = 0.0
    if stm and stm.use_vectors and stm.index:
        try:
            similar_items = stm.query(mi.content, k=5)
            avg_score = sum([item["score"] for item in similar_items]) / max(len(similar_items), 1)
            redundancy = avg_score
            print(f"[Enrich Node] Fallback redundancy (vector avg score): {redundancy:.3f}")
        except Exception as e:
            print(f"[Enrich Node] Redundancy query error: {e}")

    scarcity = 1.0 - redundancy

    # ========== transfer ==========
    if any(keyword in mi.content.lower() for keyword in ["总结", "策略", "原则", "模式"]):
        transfer = 0.8
    else:
        transfer = 1.0

    # ========== importance ==========
    if any(keyword in mi.content.lower() for keyword in ["error", "failure", "critical", "milestone", "stop"]):
        importance = 0.9
    elif any(keyword in mi.content.lower() for keyword in ["update", "info", "minor"]):
        importance = 0.5
    else:
        importance = 0.5

    # ========== relevance ==========
    if mi.meta.get("task_id") == mi.task_id:
        relevance = 0.9
    else:
        relevance = 0.5

    # ========== entities & intent fallback ==========
    entities = mi.meta.get("entities", [])
    intent = mi.meta.get("intent", "")

    # ========== Update meta ==========
    meta.update({
        "redundancy": redundancy,
        "scarcity": scarcity,
        "transfer": transfer,
        "importance": importance,
        "relevance": relevance,
        "entities": entities,
        "intent": intent
    })

    # ========== Update Score ==========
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

print("\n🔬 Testing MiniLM encoding separately:")
embedding = encode_text(enriched_mi.content)
print(f"Embedding shape: {embedding.shape}")
