# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
from typing import Any, Dict, List
from difflib import SequenceMatcher

# ========== Third-Party Packages ==========
from langchain_core.documents import Document

# ========== Internal Application Modules ==========
from src.utils.neo4j_store import Neo4jStore
from src.utils.qdrant_store import QdrantStore
from config import PROCEDURE_MEMORY_DEFAULT_CFG

# ===================================================================
#                             Environment & default constants
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: ProceduralMemory
# ===================================================================
class ProceduralMemory:
    def __init__(self, embedding):
        self.semantic_store = QdrantStore(
            collection_name="procedural_memory_collection",
            db_path=PROCEDURE_MEMORY_DEFAULT_CFG["procedure_db"],
            embedding=embedding
        )

        self.graph_store = Neo4jStore(
            label="ProcedureNode",
            index_name="ProcedureMemoryIndex"
        )
        logger.info("[ProceduralMemory] ProceduralMemory initialized with separate Qdrant collection and Neo4j namespace.")

    def add_procedure(self, procedure_meta: Dict[str, Any], steps: List[Dict[str, Any]]) -> str:
        proc_name = procedure_meta.get("name", "Unnamed")
        logger.info("[ProceduralMemory] Adding new procedure: %s with %d steps.", proc_name, len(steps))

        content_text = f"Procedure: {proc_name} | Goal: {procedure_meta.get('goal', '')}\n"
        for idx, step in enumerate(steps, 1):
            content_text += f"Step {idx}: {step.get('description', '')}\n"

        doc = Document(page_content=content_text, metadata=procedure_meta)
        self.semantic_store.add_documents([doc])
        logger.debug("[ProceduralMemory] Procedure document added to semantic store.")

        proc_node_props = {
            "name": proc_name,
            "goal": procedure_meta.get("goal", ""),
            "version": procedure_meta.get("version", "v1"),
            "conditions": str(procedure_meta.get("conditions", {})),
            "tags": str(procedure_meta.get("tags", [])),
            "task_id": procedure_meta.get("task_id", "procedure_task"),
            "context": procedure_meta.get("context", "procedure_context"),
        }
        proc_id = self.graph_store.add_node_with_embedding(proc_node_props)
        logger.debug("[ProceduralMemory] Procedure node created in Neo4j with ID: %s", proc_id)

        for idx, step in enumerate(steps, 1):
            raw_step_name = step.get("name", "")
            step_name = raw_step_name.strip() or f"{proc_name}_Step{idx}"
            step_props = {
                "name": step_name,
                "description": step.get("description", ""),
                "tool": step.get("tool", ""),
                "args": str(step.get("args", {})),
                "conditions": str(step.get("conditions", {})),
                "context": procedure_meta.get("context", "procedure_context"),
                "task_id": procedure_meta.get("task_id", "procedure_task"),
            }
            step_id = self.graph_store.add_node_with_embedding(step_props, label="StepNode")
            logger.debug("[ProceduralMemory] Step node created: %s (ID: %s)", step_name, step_id)

            if proc_id and step_id:
                self.graph_store.add_relation(proc_id, step_id, "HAS_STEP")
                logger.debug("[ProceduralMemory] Linked procedure node %s -> step node %s.", proc_id, step_id)

        logger.info("✅ Procedure '%s' added with %d steps. Neo4j procedure node ID: %s", proc_name, len(steps), proc_id)
        return procedure_meta.get("task_id", "procedure_task")

    def evolve_procedure(
            self,
            base_proc_name: str,
            new_meta: Dict[str, Any],
            new_steps: List[Dict[str, Any]]
    ) -> str:
        new_proc_name = new_meta.get("name", "Unnamed")
        logger.info("[ProceduralMemory] Evolving procedure: %s → %s", base_proc_name, new_proc_name)

        new_task_id = self.add_procedure(new_meta, new_steps)

        cypher = """
        MATCH (p1:ProcedureNode {name: $base_name})
        MATCH (p2:ProcedureNode {name: $new_name})
        MERGE (p2)-[:EVOLVED_FROM]->(p1)
        MERGE (p1)-[:RECOMMENDS_NEXT]->(p2)
        """
        with self.graph_store.driver.session() as s:
            s.run(cypher, base_name=base_proc_name, new_name=new_proc_name)

        logger.info("🔄 Linked new procedure '%s' as evolution of '%s'", new_proc_name, base_proc_name)
        return new_task_id

    def store_or_evolve_procedure_from_output(self, output) -> List[str]:
        """
        🚩 Given long-term learning output, decide whether to add a new procedure or evolve an existing one.
        """
        created_task_ids = []

        procedural_steps = output.procedural_steps or []
        logger.info(f"[ProceduralMemory] 📦 Processing {len(procedural_steps)} procedural step(s)...")

        for idx, proc in enumerate(procedural_steps):
            if hasattr(proc, "model_dump"):
                proc_dict = proc.model_dump()
            elif isinstance(proc, dict):
                proc_dict = proc
            else:
                logger.warning("[ProceduralMemory] Unsupported step type: %s", type(proc))
                continue

            meta = proc_dict["procedure_meta"]
            steps = proc_dict["steps"]
            goal_text = meta.get("goal", "").strip()

            logger.debug(f"[ProceduralMemory] Step {idx + 1}: goal='{goal_text[:80]}...'")

            base_name = self._find_similar_procedure_name(goal_text)

            if base_name:
                logger.info(
                    f"[ProceduralMemory] 🔁 Evolving procedure '{base_name}' based on new steps..."
                )
                task_id = self.evolve_procedure(base_name, meta, steps)
            else:
                logger.info(
                    f"[ProceduralMemory] 🆕 Adding new procedure for goal: '{goal_text[:60]}...'"
                )
                task_id = self.add_procedure(meta, steps)

            created_task_ids.append(task_id)

        logger.info(f"[ProceduralMemory] ✅ Stored/evolved {len(created_task_ids)} procedure(s).")
        return created_task_ids

    def _find_similar_procedure_name(self, goal_text: str, threshold: float = 0.82) -> str | None:
        """
        🚩 Search semantic memory for the most similar procedure goal.
        Return the matching procedure name if similarity exceeds threshold.
        """
        logger.debug(f"[ProceduralMemory] 🔍 Looking for similar procedure (goal='{goal_text[:80]}...')")

        results = self.query_procedure_semantic(goal_text, top_k=1)
        if not results:
            logger.debug("[ProceduralMemory] No procedures found in semantic memory.")
            return None

        doc = results[0]
        stored_name = doc["metadata"].get("name", "")
        stored_goal = doc["metadata"].get("goal", "")
        score = self._text_similarity(goal_text, stored_goal)

        logger.debug(
            f"[ProceduralMemory] Comparing with stored goal='{stored_goal[:60]}...' → similarity={score:.2f}"
        )

        if score >= threshold:
            logger.info(
                f"[ProceduralMemory] ✅ Matched existing procedure '{stored_name}' "
                f"(similarity={score:.2f} ≥ threshold={threshold})"
            )
            return stored_name

        logger.info(
            f"[ProceduralMemory] ❌ No sufficiently similar procedure found (similarity={score:.2f} < threshold={threshold})"
        )
        return None

    @staticmethod
    def _text_similarity(a: str, b: str) -> float:
        """
        Compute similarity between two strings using SequenceMatcher.
        """
        return SequenceMatcher(None, a, b).ratio()

    def query_procedure_semantic(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        logger.info("[ProceduralMemory] Semantic query: '%s' (top_k=%d)", query, top_k)
        results = self.semantic_store.query(query, k=top_k)
        logger.debug("[ProceduralMemory] Semantic query returned %d results.", len(results))
        return results

    def recommend_next_procedures(self, current_proc_name: str, top_k: int = 3) -> List[str]:
        logger.info("[ProceduralMemory] Recommending next procedures for: %s", current_proc_name)

        cypher = """
        MATCH (p1:ProcedureNode {name: $context})-[:RECOMMENDS_NEXT]->(p2:ProcedureNode)
        RETURN p2.name AS next_name LIMIT $top_k
        """
        next_list = []
        with self.graph_store.driver.session() as s:
            records = s.run(cypher, context=current_proc_name, top_k=top_k)
            for rec in records:
                next_list.append(rec["next_name"])

        logger.info("[ProceduralMemory] Next procedure recommendations: %s", next_list)
        return next_list

    def close(self):
        self.semantic_store.flush()
        self.graph_store.close()
        logger.info("🟢 AdvancedProceduralMemory closed and flushed.")
