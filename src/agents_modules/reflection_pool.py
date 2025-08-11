# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import uuid
import logging
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)
# ========== Third-Party Packages ==========
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from qdrant_client.http import models as rest_models

# ========== Internal Application Modules ==========
from config import ENV, REFLECTION_POOL_DEFAULT_CFG

# ===================================================================
#                             CLASS: ReflectionPool
# ===================================================================
class ReflectionPool:
    """Supports cross-agent sharing and structured storage in JSON with extended meta."""
    _global_instance: Optional["ReflectionPool"] = None

    @staticmethod
    def get_global_instance():
        if ReflectionPool._global_instance is None:
            ReflectionPool._global_instance = ReflectionPool()
        return ReflectionPool._global_instance

    def __init__(
        self,
        collection_name: str = "reflection_pool",
        host: str = ENV["QDRANT_HOST"],
        port: int = ENV["QDRANT_PORT"],
        embedding_dim: int = REFLECTION_POOL_DEFAULT_CFG["embedding_dim"],
        model_name: str = REFLECTION_POOL_DEFAULT_CFG["model_name"],
    ):
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name
        self.embedding_model = SentenceTransformer(model_name)
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=rest_models.VectorParams(
                    size=embedding_dim,
                    distance=rest_models.Distance.COSINE
                ),
            )
        else:
            print(f"Collection {collection_name} already exists, skip creation.")

    def add(
            self,
            level: str,
            content: str,
            meta: Dict
    ):
        """
        Add a reflection with extended meta-data.
        """
        vector = self.embedding_model.encode(content, normalize_embeddings=True).tolist()
        point_id = uuid.uuid4().hex

        payload = {
            "level": level,
            "content": content,
            **meta,
        }
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload
                )
            ],
        )

    def add_fewshot(
            self,
            content: str,
            meta: Dict[str, Any],
    ):
        """
        Add a few-shot entry into the reflection pool with type = 'fewshot'.
        """
        vector = self.embedding_model.encode(content, normalize_embeddings=True).tolist()
        point_id = uuid.uuid4().hex
        payload = {
            "type": "fewshot",
            "content": content,
            **meta,
        }
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload
                )
            ]
        )
        logger.info(f"[ReflectionPool] ✅ Few-shot added to pool with meta: {meta}")

    def retrieve(
            self,
            query: str,
            k: int = 3,
            meta_filter: Optional[Dict[str, str]] = None
    ) -> List[Dict]:
        """
        Retrieve reflections containing a query in content or specific meta-key.
        """
        vector = self.embedding_model.encode(query, normalize_embeddings=True).tolist()

        # Build meta-filter conditions
        query_filter = None
        if meta_filter:
            conditions = [
                rest_models.FieldCondition(
                    key=k,
                    match=rest_models.MatchValue(value=v)
                ) for k, v in meta_filter.items()
            ]
            query_filter = rest_models.Filter(must=conditions)

        # Perform search
        results = self.client.query_points(
            collection_name=self.collection_name,
            query_vector=vector,
            limit=k,
            query_filter=query_filter,
        )
        return [{"payload": r.payload, "score": r.score} for r in results.results]

    def count(self) -> int:
        """
        Get the total number of stored reflections.
        """
        res = self.client.count(collection_name=self.collection_name, exact=True)
        return res.count

    def delete_all(self):
        """
        Clear all reflections (dangerous!).
        """
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=rest_models.FilterSelector(
                filter=rest_models.Filter(must=[])
            ),
        )

    def delete_by_filter(self, meta_filter: Dict[str, str]):
        """
        Delete reflections matching meta-filter.
        """
        conditions = [
            rest_models.FieldCondition(
                key=k,
                match=rest_models.MatchValue(value=v)
            ) for k, v in meta_filter.items()
        ]
        query_filter = rest_models.Filter(must=conditions)
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=rest_models.FilterSelector(filter=query_filter),
        )