# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
from typing import List, Dict, Any

# ========== Third-Party Packages ==========
from langchain_qdrant import QdrantVectorStore as Qdrant
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

# ===================================================================
#                             Environment & default constants
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class QdrantStore:
    def __init__(
            self,
            collection_name: str,
            model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
            db_path: str = "./qdrant_data",
            embedding: HuggingFaceEmbeddings = None

    ):
        self.collection_name = collection_name
        self.db_path = db_path
        if embedding is not None:
            self.embedding = embedding
        else:
            # Explicitly create SentenceTransformer with CPU
            sentence_model = SentenceTransformer(model_name, device="cpu")
            embedding = HuggingFaceEmbeddings(model_name=model_name)
            embedding._client = sentence_model
            self.embedding = embedding

        self.qdrant_client = QdrantClient(path=db_path)

        if not self.qdrant_client.collection_exists(collection_name):
            self.qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=qdrant_models.VectorParams(
                    size=len(self.embedding.embed_query("test")),
                    distance=qdrant_models.Distance.COSINE
                )
            )
            logger.info(f"Created new Qdrant collection: {collection_name}")
        else:
            logger.info(f"Collection {collection_name} already exists, skip creation.")

        self.index = Qdrant(
            client=self.qdrant_client,
            collection_name=collection_name,
            embedding=self.embedding,
        )

        logger.info(f"Initialized Qdrant store for collection: {collection_name}")

    def add_documents(self, docs: List[Document]):
        self.index.add_documents(docs)
        logger.info(f"Added {len(docs)} documents to collection: {self.collection_name}")

    def query(self, query_text: str, k: int = 3) -> List[Dict[str, Any]]:
        results = self.index.similarity_search_with_score(query_text, k=k, score_threshold=0.85,)
        logger.info(f"Performed Qdrant query: '{query_text}', top_k={k}")
        return [
            {
                "text": doc.page_content,
                "metadata": doc.metadata,
                "score": score,
            }
            for doc, score in results
        ]

    def flush(self):
        logger.info(f"Qdrant collection {self.collection_name} persisted (Qdrant local mode saves automatically).")

    def close(self) -> None:
        """
        Close the underlying QdrantLocal client and release the file lock.
        Safe to call multiple times.
        """
        try:
            self.qdrant_client.close()  # QdrantClient 已暴露 close()
            logger.info("Qdrant client closed; lock released.")
        except AttributeError:
            # older qdrant-client versions (<1.4) 用的是 _client.close()
            if hasattr(self.qdrant_client, "_client"):
                self.qdrant_client._client.close()
                logger.info("Qdrant _client closed; lock released.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
