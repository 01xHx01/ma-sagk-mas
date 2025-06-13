import math
import time
from typing import Any, Dict, Optional, Tuple


class MemoryItem:
    def __init__(
            self,
            mtype: str,
            content: str,
            meta: Dict[str, Any],
            layer: str,
            lambdas: Tuple[float, float, float],
            mus: Tuple[float, float, float],
            ts_acq: Optional[float] = None,
            access: int = 0,
    ):
        self.mtype = mtype
        self.content = content
        self.meta = meta
        self.layer = layer
        self.lambdas = lambdas
        self.mus = mus
        self.ts_acq = ts_acq or time.time()
        self.access = access

    # ------------------------------------------------------------------ #
    #                       scoring
    # ------------------------------------------------------------------ #
    def forget_score(self) -> float:
        lambda1, lambda2, lambda3 = self.lambdas
        age = time.time() - self.ts_acq
        freq = self.access + 1
        redundancy = self.meta.get("redundancy", 0.0)
        return lambda1 * math.log1p(age) + lambda2 / freq + lambda3 * redundancy

    def retain_score(self,
                     relevance: float = 1.0
                     ) -> float:
        mu1, mu2, mu3 = self.mus
        scarcity = self.meta.get("scarcity", 1.0)
        transfer = self.meta.get("transfer", 1.0)
        return mu1 * relevance + mu2 * scarcity + mu3 * transfer

    # ------------------------------------------------------------------ #
    #                       serialization
    # ------------------------------------------------------------------ #
    def to_json(self) -> Dict[str, Any]:
        return {
            "mtype": self.mtype,
            "content": self.content,
            "meta": self.meta,
            "layer": self.layer,
            "ts_acq": self.ts_acq,
            "access": self.access,
        }

    @staticmethod
    def from_json(data: Dict[str, Any],
                  lambdas,
                  mus
                  ) -> "MemoryItem":
        return MemoryItem(
            data["mtype"],
            data["content"],
            data.get("meta", {}),
            data["layer"],
            tuple(lambdas),
            tuple(mus),
            ts_acq=data.get("ts_acq"),
            access=data.get("access", 0),
        )
