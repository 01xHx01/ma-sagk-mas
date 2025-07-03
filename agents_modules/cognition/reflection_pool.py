# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
import numpy as np
from typing import Dict, List, Optional, Tuple

# ========== Third-Party Packages ==========
import faiss
from sentence_transformers import SentenceTransformer

# ========== Internal Application Modules ==========
from agents_modules.memory.memory_item import MemoryItem
from agents_modules.profiling import Profile

# ===================================================================
#                             CLASS: ReflectionPolicy
# ===================================================================
class ReflectionPolicy:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self, profile: Profile):
        exp = profile.psych.exploration_rate
        self.relevance_threshold = 0.6 + 0.4 * exp
        self.value_threshold = 0.8
        self.max_recent = 5

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def should_reflect(self, item: MemoryItem) -> bool:
        return (
            item.relevance_score >= self.relevance_threshold or
            item.value_score >= self.value_threshold
        )

    def select_for_reflection(self, trace: List[MemoryItem]) -> List[MemoryItem]:
        recent_items = trace[-self.max_recent:]
        return [item for item in recent_items if self.should_reflect(item)]

# ===================================================================
#                             CLASS: SemanticRetriever
# ===================================================================
class SemanticRetriever:
    def __init__(self, dim=384):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = faiss.IndexFlatIP(dim)
        self.meta  = []

    def add(self, text:str, payload):
        vec = self.model.encode([text], normalize_embeddings=True)
        self.index.add(vec)
        self.meta.append(payload)

    def search(self, query:str, k:int=3):
        if self.index.ntotal == 0:
            return []
        vec = self.model.encode([query], normalize_embeddings=True)
        D, I = self.index.search(vec, k)
        valid_indices = [i for i in I[0] if i >= 0 and i < len(self.meta)]
        return [self.meta[i] for i in valid_indices[:k]]

# ===================================================================
#                             CLASS: ReflectionPool
# ===================================================================
class ReflectionPool:
    """Supports cross-agent sharing and structured storage in JSON with extended meta."""

    def __init__(self):
        self.pool: List[Dict] = []

    def add(
            self,
            level: str,
            content: str,
            meta: Dict
    ):
        """
        Add a reflection with extended meta-data.
        """
        record = {
            "level": level,
            "content": content,
            "meta": meta  # Store full meta-dict
        }
        self.pool.append(record)

    def retrieve(self, query: str, k=3, meta_key: Optional[str] = None) -> List[Dict]:
        """
        Retrieve reflections containing query in content or specific meta key.
        """
        if meta_key:
            filtered = [
                r for r in self.pool
                if meta_key in r["meta"]
                and query in json.dumps(r["meta"][meta_key], ensure_ascii=False)
            ]
        else:
            filtered = [r for r in self.pool if query in r["content"]]
        return filtered[:k]