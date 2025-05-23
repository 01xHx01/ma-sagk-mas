from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List
from utils.vector_client import VectorClient

# ──────────── Memory mixin ────────────
class MemoryMixin:
    """
    Inherit to others.
    """    
    def __init__(self):
        self._vector = VectorClient() # Deep semantic memory
        self._kv: Dict[str, Any] = {} # Short-term status or mark

    def memorize(self, text: str, meta: Dict[str, Any] | None = None):
        self._vector.add(text, meta or {})

    def recall(self, query: str, k: int = 4) -> List[str]:
        return self._vector.search(query, k)

# ──────────── Base Agent ────────────
class BaseAgent(ABC, MemoryMixin):
    """
    Abstract base class for all agents in MAS.

    Subclasses ** only need to ** override the necessary methods in the three major stages of `perceive/decide/act`;
    Commonalities (message queues, logs, statistical indicators) are all preceded in the base class.
    """
    def __init__(self, name: str, 
                 role: str | None = None,
                 **kwargs,
                 ):
        if kwargs:
            unknown = ", ".join(kwargs)
            raise TypeError(f"BaseAgent got unexpected arguments: {unknown}")
        MemoryMixin.__init__(self)
        self.name = name
        self.role = role or "generic"

    # -------- Life cycle hook --------
    def run(self, *args, **kwargs) -> Any:
        obs = self.perceive(*args, **kwargs)
        decision = self.decide(obs)
        return self.act(decision)

    @abstractmethod
    def perceive(self, *args, **kwargs) -> Any:
        ...

    @abstractmethod
    def decide(self, observation: Any) -> Any:
        ...

    @abstractmethod
    def act(self, decision: Any) -> Any:
        ...

    # -------- Interaction --------
    def send(self, other: "BaseAgent", msg: str) -> Any:
        """Synchronize messages; can also be transformed into event bus/Actor-model."""
        return other.receive(msg)

    def receive(self, msg: str) -> Any:
        self.memorize(msg, {"sender": "external"})
        return f"{self.name} got: {msg}"
