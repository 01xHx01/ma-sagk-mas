from sentence_transformers import SentenceTransformer
import faiss, numpy as np, threading

class VectorClient:
    def __init__(self, dim: int = 768, model_name: str = "all-mpnet-base-v2"):
        self._model = SentenceTransformer(model_name)
        self._index = faiss.IndexFlatIP(dim)
        self._docs, self._meta = [], []
        self._lock = threading.Lock()

    def _embed(self, texts: list[str]):
        emb = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return emb.astype("float32")

    def add(self, text: str, meta: dict):
        with self._lock:
            self._index.add(self._embed([text]))
            self._docs.append(text)
            self._meta.append(meta)

    def search(self, query: str, k: int = 4):
        if not self._docs:
            return []
        emb = self._embed([query])
        _, idx = self._index.search(emb, k)
        return [self._docs[i] for i in idx[0] if i != -1]
