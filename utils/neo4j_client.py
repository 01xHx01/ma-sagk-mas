from neo4j import GraphDatabase
from neo4j_graphrag.retrievers import VectorRetriever
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from config import get_settings

_cfg = get_settings()

class Neo4jClient:
    """A wrapper for GraphRAG using Neo4j and OpenAI."""
    def __init__(self, 
                 index_name: str = "default-index"): # Specify the vector index name in Neo4j
        self.driver = GraphDatabase.driver(_cfg.neo4j_uri,
                                            auth=(_cfg.neo4j_username, _cfg.neo4j_password))
        
        embedder = OpenAIEmbeddings(model="text-embedding-3-small")
        retriever = VectorRetriever(self.driver, 
                                    index_name, 
                                    embedder=embedder)
        
        llm = OpenAILLM(model_name="gpt-4o",
                        model_params={"temperature": 0},
                        api_key=_cfg.openai_api_key)
    
        self.rag = GraphRAG(retriever=retriever, llm=llm)

    def rag_query(self, question: str, top_k: int = 5) -> str:
        """
        Uses GraphRAG to answer a natural language question.
        """
        print(f"[GraphRAG] Query: {question}")
        response = self.rag.search(query_text=question, retriever_config={"top_k": top_k})
        return response.answer

    def close(self):
        self.driver.close()
