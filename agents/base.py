from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List
from collections import deque
import time, math

# =========================
# Profiling Module
# =========================
class ProfileBase(ABC):
    @abstractmethod
    def summary(self) -> str:
        ...

class DefaultProfile(ProfileBase):
    def __init__(self, name: str, role: str = "agent", age: int = 0, gender: str = "unspecified",
                 career: str = "unknown", personality: str = "neutral", relationships: Dict[str, str] = {}):
        self.name = name
        self.role = role
        self.personality = personality
        self.relationships = relationships

    def summary(self) -> str:
        return f"{self.name} ({self.role}) | Personality: {self.personality} Relationships: {self.relationships}"


# =========================
# World Model
# =========================
class WorldModel(ABC):
    @abstractmethod
    def predict(self, state: Dict[str, Any], action: str) -> Dict[str, Any]:
        ...

class StaticWorldModel(WorldModel):
    def predict(self, state: Dict[str, Any], action: str) -> Dict[str, Any]:
        return {"next_state": f"Result of {action}"}

# =========================
# Perception Module
# =========================
class PerceptionModel(ABC):
    @abstractmethod
    def observe(self, raw_input: Any) -> Dict:
        ...

class SimplePerception(PerceptionModel):
    def observe(self, raw_input: Any) -> Dict:
        # Simulate perceptual encoding
        return {"observation": raw_input, "timestamp": time.time()}


# =========================
# Memory Module
# =========================
class MemoryBackend(ABC):
    @abstractmethod
    def store(self, data: Any, meta: Dict[str, Any] = {}):
        ...
    @abstractmethod
    def recall(self, query: Any, k: int = 4) -> List[Any]:
        ...

class VectorMemory(MemoryBackend):
    def __init__(self):
        from utils.vector_client import VectorClient
        self.vector = VectorClient()

    def store(self, data: str, meta: Dict[str, Any] = {}):
        self.vector.add(data, meta)

    def recall(self, query: str, k: int = 4) -> List[str]:
        return self.vector.search(query, k)

class KeywordMemory(MemoryBackend):
    def __init__(self):
        self.kv: Dict[str, List[str]] = {}

    def store(self, data: str, meta: Dict[str, Any] = {}):
        for kw in meta.get("keywords", []):
            self.kv.setdefault(kw, []).append(data)

    def recall(self, query: str, k: int = 4) -> List[str]:
        return self.kv.get(query, [])[:k]

class MemoryCell:
    def __init__(self, value: Any, timestamp: float = None, strength: float = 1.0):
        self.value = value
        self.timestamp = timestamp or time.time()
        self.strength = strength

class ForgetStrategy(ABC):
    @abstractmethod
    def decay(self, time_passed: float, strength: float) -> float:
        ...

class ExponentialForget(ForgetStrategy):
    def __init__(self, decay_rate: float = 0.01):
        self.decay_rate = decay_rate

    def decay(self, time_passed: float, strength: float) -> float:
        return strength * math.exp(-self.decay_rate * time_passed)
    
class MemorySystem:
    def __init__(self,forget_strategy: ForgetStrategy = None):
        from collections import deque
        self.sensory = deque(maxlen=10)
        self.short_term: Dict[str, Any] = {}
        self.short_term_queue = deque(maxlen=20)
        self.working: Dict[str, MemoryCell] = {}
        self.abstract: Dict[str, Any] = {}

        self.backends: Dict[str, MemoryBackend] = {}
        self.current_backend: str = "default"
        self.forget_strategy = forget_strategy or ExponentialForget()
        self.working_expiry = 300  # seconds

    def register_backend(self, name: str, backend: MemoryBackend):
        self.backends[name] = backend
        if len(self.backends) == 1:
            self.current_backend = name

    def switch_backend(self, name: str):
        if name in self.backends:
            self.current_backend = name

    def store_sensory(self, observation: Any):
        self.sensory.append(observation)

    def store_short_term(self, key: str, value: Any):
        if key not in self.short_term_queue:
            if len(self.short_term_queue) == self.short_term_queue.maxlen:
                old_key = self.short_term_queue.popleft()
                self.short_term.pop(old_key, None)
            self.short_term_queue.append(key)
        self.short_term[key] = value

    def get_short_term(self, key: str) -> Any:
        return self.short_term.get(key)

    def store_working(self, key: str, value: Any, strength: float = 1.0):
        self.working[key] = MemoryCell(value, strength=strength)

    def get_working(self, key: str, decay_rate: float = 0.01) -> Any:
        cell = self.working.get(key)
        if not cell:
            return None
        time_passed = time.time() - cell.timestamp
        decayed_strength = cell.strength * forget_gate(time_passed, decay_rate)
        if decayed_strength < 0.2:
            del self.working[key]
            return None
        return cell.value

    def store_long_term(self, data: str, meta: Dict[str, Any] = {}):
        self.backends[self.current_backend].store(data, meta)

    def recall_long_term(self, query: str, k: int = 4) -> List[Any]:
        return self.backends[self.current_backend].recall(query, k)

    def store_abstract(self, concept: str, definition: Any):
        self.abstract[concept] = definition

    def get_abstract(self, concept: str) -> Any:
        return self.abstract.get(concept)


# =========================
# Cognition System
# =========================
class CognitionModule:
    def __init__(self, memory: MemorySystem, world_model: WorldModel):
        self.memory = memory
        self.world_model = world_model

    def reason(self, goal: str, current_state: Dict[str, Any]) -> str:
        retrieved = self.memory.recall_long_term(goal, k=3)
        prediction = self.world_model.predict(current_state, action=goal)
        return f"Reasoned action for {goal} based on {retrieved} and predicted {prediction}"


# =========================
# Action System
# =========================
class ActionModule:
    def __init__(self):
        self.history = []

    def execute(self, action: str) -> str:
        self.history.append((time.time(), action))
        return f"Executed: {action}"

""" Communication System """

""" Base Agent """
class BaseAgent(ABC):
    """
    Abstract base class for all agents in MAS.

    Subclasses ** only need to ** override the necessary methods in the three major stages of `perceive/decide/act`;
    Commonalities (message queues, logs, statistical indicators) are all preceded in the base class.
    """
    def __init__(self, 
                 name: str, 
                 role: str | None = None,
                 **kwargs,
                 ):
        
        if kwargs:
            unknown = ", ".join(kwargs)
            raise TypeError(f"BaseAgent got unexpected arguments: {unknown}")
            
        self.name = name
        self.role = role or "generic"
        self.memory = MemorySystem()
        
        self.memory.register_backend("vector", VectorMemory())
        self.memory.register_backend("keyword", KeywordMemory())
        self.memory.switch_backend("vector")
        
    # ─── Life cycle hook ───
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

    # ─── Interaction ───
    def send(self, other: "BaseAgent", msg: str) -> Any:
        """Synchronize messages; can also be transformed into event bus/Actor-model."""
        return other.receive(msg)

    def receive(self, msg: str) -> Any:
        self.memorize(msg, {"sender": "external"})
        return f"{self.name} got: {msg}"
