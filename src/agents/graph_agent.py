from __future__ import annotations

from src.meta_strategy import get_settings
from .llm_agent import LLMEmbeddedAgent
from utils.neo4j_store import Neo4jClient
from src.agents.base_agent import BaseAgent

_cfg = get_settings()

class GraphAgent(BaseAgent):
    """
    Have LLM reasoning + Neo4j graph reading and writing skills.
    """
    def __init__(self, 
                 name: str, 
                 index_name: str = "idx_entity_embedding",
                 **kwargs):
        super().__init__(name, **kwargs)
        self._graph: Neo4jClient = Neo4jClient(index_name=index_name)
        print("Graph_agent is initialized.")
        
    def perceive(self, user_input: str) -> str:
        return user_input.strip()
    
    def decide(self, observation: str) -> str:
        print(f"[GraphAgent] querying: {observation}")
        return self._graph.rag_query(observation)
    
    def act(self, decision: str) -> str:
        self.memorize(decision, {"type": "rag"})
        return decision
    
    def __del__(self):
        try:
            self._graph.close()
        except Exception:
            pass