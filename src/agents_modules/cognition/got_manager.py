"""
@File: got_manager$.py
@Author: 10045
@Date: 2025/7/9
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
from typing import List, Dict, Optional, Any
from pydantic import BaseModel
import uuid

logger = logging.getLogger(__name__)
# ===================================================================
#                             UTILS & TYPES
# ===================================================================
class ThoughtNode(BaseModel):
    node_id: str
    content: str
    parent_ids: List[str] = []
    children_ids: List[str] = []
    score: float = 0.0
    level: Optional[str] = None  # e.g., "low", "mid", "high"
    meta: Dict[str, Any] = {}


class GraphOfThought(BaseModel):
    nodes: Dict[str, ThoughtNode] = {}
    root_ids: List[str] = []

# ===================================================================
#                             CLASS: GoTManager
# ===================================================================
class GoTManager:
    def __init__(self):
        self.graph = GraphOfThought()
        logger.info("[GoTManager] Initialized new GraphOfThought.")

    def add_thought(
            self,
            content: str,
            parent_ids: Optional[List[str]] = None,
            score: float = 0.0,
            level: Optional[str] = None,
            meta: Optional[Dict] = None
    ) -> str:
        node_id = uuid.uuid4().hex
        node = ThoughtNode(
            node_id=node_id,
            content=content,
            parent_ids=parent_ids or [],
            score=score,
            level=level,
            meta=meta or {}
        )
        self.graph.nodes[node_id] = node

        for pid in parent_ids or []:
            if pid in self.graph.nodes:
                self.graph.nodes[pid].children_ids.append(node_id)

        if not parent_ids:
            self.graph.root_ids.append(node_id)

        logger.info(f"[GoTManager] ✅ Added thought node: {node_id} | Score: {score:.2f} | Level: {level} | Content preview: {content[:100]}...")
        return node_id

    def prune_low_score(self, threshold: float = 0.1):
        to_remove = [nid for nid, node in self.graph.nodes.items() if node.score < threshold]
        logger.info(f"[GoTManager] 🧹 Pruning nodes with score below {threshold}. Total to remove: {len(to_remove)}")

        for nid in to_remove:
            self._remove_subtree(nid)

        logger.info(f"[GoTManager] ✅ Pruning complete. Remaining nodes: {len(self.graph.nodes)}")

    def _remove_subtree(self, node_id: str):
        node = self.graph.nodes.pop(node_id, None)
        if not node:
            logger.warning(f"[GoTManager] ⚠️ Node {node_id} not found during pruning.")
            return

        for child_id in node.children_ids:
            self._remove_subtree(child_id)

        if node_id in self.graph.root_ids:
            self.graph.root_ids.remove(node_id)

        logger.debug(f"[GoTManager] 🗑️ Removed subtree rooted at node {node_id}")

    def merge_nodes(self, target_id: str, source_ids: List[str]):
        target = self.graph.nodes.get(target_id)
        if not target:
            logger.error(f"[GoTManager] ❌ Merge failed: Target node {target_id} not found.")
            return

        logger.info(f"[GoTManager] 🔗 Merging nodes into target: {target_id} | Sources: {source_ids}")

        for sid in source_ids:
            source = self.graph.nodes.pop(sid, None)
            if not source:
                logger.warning(f"[GoTManager] ⚠️ Source node {sid} not found during merge. Skipping.")
                continue

            target.content += f"\n[Merged from {sid}]: {source.content}"
            target.children_ids.extend(source.children_ids)

            for child_id in source.children_ids:
                child = self.graph.nodes.get(child_id)
                if child:
                    child.parent_ids = [pid if pid != sid else target_id for pid in child.parent_ids]

        for sid in source_ids:
            if sid in self.graph.root_ids:
                self.graph.root_ids.remove(sid)

        logger.info(f"[GoTManager] ✅ Merge complete for target node {target_id}.")

    def export_graph(self) -> Dict:
        logger.info("[GoTManager] 📤 Exporting graph data.")
        return self.graph.model_dump()

    def import_graph(self, graph_data: Dict):
        self.graph = GraphOfThought(**graph_data)
        logger.info("[GoTManager] 📥 Imported graph data.")

# ===================================================================
#                             MAIN
# ===================================================================
if __name__ == "__main__":
    got_manager = GoTManager()

    root_id = got_manager.add_thought("Initial thought", score=0.5, level="low")
    child_id = got_manager.add_thought("Expanded thought", parent_ids=[root_id], score=0.6, level="mid")
    alt_child_id = got_manager.add_thought("Alternative branch", parent_ids=[root_id], score=0.2, level="mid")

    got_manager.prune_low_score(threshold=0.3)

    graph_data = got_manager.export_graph()
    print(graph_data)

    node_a = got_manager.add_thought("A branch", parent_ids=[child_id], score=0.4)
    node_b = got_manager.add_thought("B branch", parent_ids=[child_id], score=0.4)
    got_manager.merge_nodes(target_id=child_id, source_ids=[node_a, node_b])

    print(got_manager.export_graph())
