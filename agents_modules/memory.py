from __future__ import annotations
import time, math, faiss, numpy as np
from sentence_transformers import SentenceTransformer
from typing import Dict, List, Any

# ========== Embedding + Vector Library ==========
_EMB = SentenceTransformer("all-MiniLM-L6-v2")
_DIM = _EMB.get_sentence_embedding_dimension()
_INDEX = faiss.IndexFlatIP(_DIM)      # Memory vector indexing
_STORE: List[Dict[str, Any]] = []     # One-to-one correspondence with vectors

def _add_to_index(text: str, meta: Dict[str, Any]):
    vec = _EMB.encode([text], normalize_embeddings=True)
    _INDEX.add(vec)
    _STORE.append({"text": text, **meta})

def _query_index(query: str, k: int):
    vec = _EMB.encode([query], normalize_embeddings=True)
    D,I = _INDEX.search(vec, k)
    return [(float(D[0][i]), _STORE[I[0][i]]) for i in range(min(k, len(I[0])))]

# ========== Memory Items ==========
class MemoryItem:
    def __init__(self, mtype: str, content: str, meta: Dict[str, Any]):
        self.mtype = mtype
        self.content = content
        self.meta   = meta
        self.ts_acq = time.time()
        self.access = 0                # Visit frequency

    # Scoring function: forget + keep
    def forget_score(self) -> float:
        age = time.time() - self.ts_acq
        freq = self.access + 1
        redundancy = self.meta.get("redundancy", 0.0)
        return 0.5*math.log1p(age) + 0.3/freq + 0.2*redundancy

    def retain_score(self, query: str) -> float:
        rel = self.meta.get("rel", 1.0)
        scarcity = self.meta.get("scarcity", 1.0)
        transfer = self.meta.get("transfer", 1.0)
        return 0.5*rel + 0.3*scarcity + 0.2*transfer

# ========== Memory Module ==========
class MemoryModule:
    """
    Three layers: perceptual (SM), short-term (STM), long-term (LTM: semantic/episodic/procedural)
    """
    def __init__(self, max_stm: int = 20):
        self.sm:  List[MemoryItem] = []
        self.stm: List[MemoryItem] = []
        self.ltm: List[MemoryItem] = []
        self.max_stm = max_stm
        
    # ------------------------------------------------------------------ #
    #                       Write                      
    # ------------------------------------------------------------------ #
    def write_event(self, event: Dict[str, Any]):
        item = MemoryItem("episodic", str(event), {"rel":1.0})
        self.stm.insert(0, item)
        if len(self.stm) > self.max_stm:
            self._gate_stm()

        # Directly write to vector library
        _add_to_index(item.content, {"mtype": item.mtype})

    # ------------------------------------------------------------------ #
    #                       public api                       
    # ------------------------------------------------------------------ #
    # ---- STM → LTM gated transfer/forget ----
    def _gate_stm(self):
        cand = self.stm.pop()  # The oldest at the end
        if cand.forget_score() < 1.2:           # Adjustable threshold
            # Stay at STM (Replay it again)
            self.stm.insert(0, cand)
        else:
            # Transfer to LTM
            self.ltm.append(cand)

    # ------------------------------------------------------------------ #
    #                       retrieve                       
    # ------------------------------------------------------------------ #
    def retrieve(self, query: str, k: int = 3) -> List[str]:
        scored = _query_index(query, k*3)
        results = []
        for s, meta in scored:
            if len(results) >= k: break
            text = meta["text"]
            results.append(text)
        return results
    
    # ------------------------------------------------------------------ #
    #                       state                       
    # ------------------------------------------------------------------ #
    def get_state(self):
        return {"stm": len(self.stm), "ltm": len(self.ltm)}