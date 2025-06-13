import json
import faiss
import os
import sqlite3
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import Any, Dict, List

# ========== Semantic memory: Embedding + Faiss + SQLite ==========
class SemanticMemory:
    """Faiss vector store with SQLite persistence."""
    def __init__(self,
                 model_name: str,
                 db_path: str):
        self.model = SentenceTransformer(model_name)
        self.db_path = db_path
        self.dim = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dim)
        self.meta: List[Dict[str, Any]] = []

        if os.path.isfile(db_path):
            self._load_db()

    def _embed(self,
               text: str,
               ) -> np.ndarray:
        """
        Generate normalized sentence embedding.
        """
        return self.model.encode([text], normalize_embeddings=True)

    # -------- write --------
    def add(self,
            text: str,
            meta: Dict[str, Any]
            )-> None:
        vec = self._embed(text)
        self.index.add(vec)
        self.meta.append({"text": text, **meta})

    # -------- retrieve --------
    def query(self,
              query: str,
              k: int = 3
              ) -> List[Dict[str, Any]]:
        if self.index.ntotal == 0:
            return []
        vec = self._embed(query)
        D, I = self.index.search(vec, k)
        return [
            {"text": self.meta[i]["text"], "score": float(D[0][rank])}
            for rank, i in enumerate(I[0][:k]) if i < len(self.meta)
        ]

    # -------- persistence --------
    def flush(self):
        self._save_db()

    def _save_db(self):
        """
        Save embeddings and metadata to SQLite.
        """
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            "CREATE TABLE IF NOT EXISTS embeddings"
            "(id INTEGER PRIMARY KEY, text TEXT, meta TEXT, vec BLOB)"
        )
        cur.execute("DELETE FROM embeddings")
        for m, vec in zip(self.meta,
                          self.index.reconstruct_n(0, self.index.ntotal)):
            meta_json = json.dumps(m, ensure_ascii=False)
            cur.execute(
                "INSERT INTO embeddings (text, meta, vec) VALUES (?, ?, ?)",
                (m["text"], meta_json, vec.astype(np.float32).tobytes())
            )
        conn.commit()
        conn.close()

    def _load_db(self):
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()

        cur.execute("SELECT text, meta, vec FROM embeddings")
        rows = cur.fetchall()

        if not rows:
            conn.close(); return
        dim = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(dim)
        for text, meta, vec_bytes in rows:
            vec = np.frombuffer(vec_bytes, dtype=np.float32).reshape(1, -1)
            self.index.add(vec)
            self.meta.append(json.loads(meta))
        conn.close()
