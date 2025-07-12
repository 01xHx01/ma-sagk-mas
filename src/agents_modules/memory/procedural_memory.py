# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
import os
import logging
from typing import Any, Dict, List

# ========== Third-Party Packages ==========
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# ========== Internal Application Modules ==========
from .memory_item import MemoryItem
from utils.neo4j_store import Neo4jStore
from utils.qdrant_store import QdrantStore
from config import PROCEDURE_MEMORY_DEFAULT_CFG, LOG_DIR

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
        logger.info("✅ AdvancedProceduralMemory initialized with separate Qdrant collection and Neo4j namespace.")

    def add_procedure(self, procedure_meta: Dict[str, Any], steps: List[Dict[str, Any]]) -> str:
        """Add a new procedure with metadata and step definitions."""
        content_text = f"Procedure: {procedure_meta.get('name', 'Unnamed')} | Goal: {procedure_meta.get('goal', '')}\n"
        for idx, step in enumerate(steps, 1):
            content_text += f"Step {idx}: {step.get('description', '')}\n"

        item = MemoryItem(
            agent_id=procedure_meta.get("agent_id", "agent_default"),
            task_id=procedure_meta.get("task_id", "procedure_task"),
            episodic_id=procedure_meta.get("episodic_id"),
            type="procedure",
            content=content_text,
            context=procedure_meta.get("context", "procedure_context"),
            meta=procedure_meta
        )

        doc = Document(page_content=item.content, metadata=procedure_meta)
        self.semantic_store.add_documents([doc])

        proc_node_props = {
            "name": procedure_meta.get("name", "Unnamed"),
            "goal": procedure_meta.get("goal", ""),
            "version": procedure_meta.get("version", "v1"),
            "conditions": str(procedure_meta.get("conditions", {})),
            "tags": str(procedure_meta.get("tags", [])),
            "task_id": item.task_id,
            "context": item.context,
        }
        proc_id = self.graph_store.add_node_with_embedding(proc_node_props)

        for idx, step in enumerate(steps, 1):
            raw_step_name = step.get("name", "")
            # Use procedure name + index to ensure uniqueness if name is empty
            step_name = raw_step_name.strip() or f"{procedure_meta.get('name', 'Unnamed')}_Step{idx}"
            step_props = {
                "name": step_name,
                "description": step.get("description", ""),
                "tool": step.get("tool", ""),
                "args": str(step.get("args", {})),
                "conditions": str(step.get("conditions", {})),
                "context": item.context,
                "task_id": item.task_id,
            }
            step_id = self.graph_store.add_node_with_embedding(step_props, label="StepNode")
            if proc_id and step_id:
                self.graph_store.add_relation(proc_id, step_id, "HAS_STEP")

        logger.info(f"✅ Procedure added: {procedure_meta.get('name', 'Unnamed')} with {len(steps)} steps. Neo4j node ID: {proc_id}")
        return item.task_id

    def evolve_procedure(self, base_proc_name: str, new_meta: Dict[str, Any], new_steps: List[Dict[str, Any]]) -> str:
        """Create a new version of an existing procedure and link it as evolved."""
        new_task_id = self.add_procedure(new_meta, new_steps)

        cypher = """
        MATCH (p1:ProcedureNode {name: $base_name})
        MATCH (p2:ProcedureNode {name: $new_name})
        MERGE (p2)-[:EVOLVED_FROM]->(p1)
        MERGE (p1)-[:RECOMMENDS_NEXT]->(p2)
        """
        with self.graph_store.driver.session() as s:
            s.run(cypher, base_name=base_proc_name, new_name=new_meta.get("name", ""))

        logger.info(f"🔄 Linked new procedure '{new_meta.get('name', '')}' as evolution of '{base_proc_name}'")
        return new_task_id

    def query_procedure_semantic(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Query similar procedures using semantic search."""
        return self.semantic_store.query(query, k=top_k)

    def recommend_next_procedures(self, current_proc_name: str, top_k: int = 3) -> List[str]:
        """Recommend next procedures based on explicit Neo4j relations."""
        cypher = """
        MATCH (p1:ProcedureNode {name: $context})-[:RECOMMENDS_NEXT]->(p2:ProcedureNode)
        RETURN p2.name AS next_name LIMIT $top_k
        """
        next_list = []
        with self.graph_store.driver.session() as s:
            records = s.run(cypher, context=current_proc_name, top_k=top_k)
            for rec in records:
                next_list.append(rec["next_name"])

        logger.info(f"✨ Recommended next procedures for '{current_proc_name}': {next_list}")
        return next_list

    def close(self):
        """Flush and close all stores."""
        self.semantic_store.flush()
        self.graph_store.close()
        logger.info("🟢 AdvancedProceduralMemory closed.")
