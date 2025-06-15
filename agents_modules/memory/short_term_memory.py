import json, time, math
from typing import Dict, List, Any, Callable

import redis
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class ShortTermMemory:
    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        *,
        prefix: str = "stm",
        embed_model: str = "all-MiniLM-L6-v2",
        max_items: int = 50,
        lambda_: tuple[float, float, float] = (0.5, 0.3, 0.2),
        mu_: tuple[float, float, float] = (0.5, 0.3, 0.2),
        forget_threshold: float = 1.2,
    ):
        self.r = redis.from_url(redis_url, decode_responses=True)
        self.prefix = prefix
        self.id_counter_key = f"{prefix}:ctr"
        self.max_items = max_items

        self.model = SentenceTransformer(embed_model)
        dim = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexIDMap(faiss.IndexFlatIP(dim))

        self.lambda1, self.lambda2, self.lambda3 = lambda_
        self.mu1, self.mu2, self.mu3 = mu_
        self.forget_thr = forget_threshold

        self._load()

    def _embed(self, text: str) -> np.ndarray:
        return self.model.encode([text], normalize_embeddings=True)

    def _redis_key(self, idx: int) -> str:
        return f"{self.prefix}:{idx}"

    def _next_id(self) -> int:
        return int(self.r.incr(self.id_counter_key))

    def _forget_score(self, age: float, access: int, redundancy: float = 0.0) -> float:
        return (self.lambda1 * math.log1p(age) +
                self.lambda2 / (access + 1) +
                self.lambda3 * redundancy)

    def _retain_score(self, relevance: float = 1.0, scarcity: float = 1.0, transfer: float = 1.0) -> float:
        return (self.mu1 * relevance +
                self.mu2 * scarcity +
                self.mu3 * transfer)

    # ========== API ==========
    def add(self, text: str, meta: Dict[str, Any] | None = None) -> int:
        """
        写入 STM，自动嵌入并保存元数据。
        """
        vid = self._next_id()
        self.index.add_with_ids(self._embed(text), np.array([vid], dtype=np.int64))

        ts = time.time()
        payload = {
            "text": text,
            "meta": meta or {},
            "access": 0,
            "forget_score": 0.0,
            "retain_score": 0.0,
            "ts": ts,
        }
        self.r.set(self._redis_key(vid), json.dumps(payload, ensure_ascii=False))

        # 限制数量
        self._trim_if_needed()
        return vid

    def query(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        if self.index.ntotal == 0:
            return []
        D, I = self.index.search(self._embed(query), k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx == -1:
                continue
            raw = self.r.get(self._redis_key(idx))
            if not raw:
                continue
            doc = json.loads(raw)
            results.append({
                "id": idx,
                "text": doc["text"],
                "meta": doc["meta"],
                "access": doc["access"],
                "score": float(score)
            })
        return results

    def update_score(self, idx: int, relevance: float = 1.0):
        key = self._redis_key(idx)
        raw = self.r.get(key)
        if not raw:
            return
        doc = json.loads(raw)
        doc["access"] += 1
        age = time.time() - doc["ts"]
        doc["forget_score"] = self._forget_score(age, doc["access"])
        doc["retain_score"] = self._retain_score(relevance)
        self.r.set(key, json.dumps(doc, ensure_ascii=False))

    def forget(self):
        """
        淘汰高 forget_score 条目（Redis+FAISS）
        """
        delete_ids = []
        cursor = 0
        pattern = f"{self.prefix}:*"
        while True:
            cursor, keys = self.r.scan(cursor=cursor, match=pattern, count=500)
            for k in keys:
                doc = json.loads(self.r.get(k))
                if doc["forget_score"] >= self.forget_thr:
                    idx = int(k.split(":")[1])
                    delete_ids.append(idx)
                    self.r.delete(k)
            if cursor == 0:
                break
        if delete_ids:
            self.index.remove_ids(np.array(delete_ids, dtype=np.int64))

    def gate_to_ltm(self, condition_fn: Callable[[Dict[str, Any]], bool]) -> List[Dict[str, Any]]:
        """
        将符合条件的条目迁移出 STM（如 retain_score > 阈值）
        返回被迁移的完整条目列表
        """
        migrated = []
        cursor = 0
        pattern = f"{self.prefix}:*"
        while True:
            cursor, keys = self.r.scan(cursor=cursor, match=pattern, count=500)
            for k in keys:
                doc = json.loads(self.r.get(k))
                if condition_fn(doc):
                    idx = int(k.split(":")[1])
                    migrated.append(doc)
                    self.r.delete(k)
                    self.index.remove_ids(np.array([idx], dtype=np.int64))
            if cursor == 0:
                break
        return migrated

    # ========== internal ==========
    def _load(self):
        pattern = f"{self.prefix}:*"
        cursor = 0
        vecs, ids = [], []
        while True:
            cursor, keys = self.r.scan(cursor=cursor, match=pattern, count=1000)
            for k in keys:
                idx = int(k.split(":")[1])
                doc = json.loads(self.r.get(k))
                vecs.append(self._embed(doc["text"]))
                ids.append(idx)
            if cursor == 0:
                break
        if ids:
            self.index.add_with_ids(np.vstack(vecs), np.array(ids, dtype=np.int64))

    def _trim_if_needed(self):
        """
        限制 Redis 中的数量不超过 max_items。
        """
        keys = self.r.keys(f"{self.prefix}:*")
        if len(keys) > self.max_items:
            scores = []
            for k in keys:
                doc = json.loads(self.r.get(k))
                scores.append((doc.get("forget_score", 0.0), k))
            scores.sort(reverse=True)  # forget_score 高的排前面
            for _, k in scores[:len(keys)-self.max_items]:
                idx = int(k.split(":")[1])
                self.r.delete(k)
                self.index.remove_ids(np.array([idx], dtype=np.int64))

    def flush(self):
        # Redis auto-persistence; optional FAISS write support
        pass