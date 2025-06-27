# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
import math
import time
from typing import Any, Dict, Optional, Tuple, cast

# ========== Third-Party Packages ==========
from pydantic import BaseModel, Field

# ===================================================================
#                             CLASS: EventRecord
# ===================================================================

class EventRecord(BaseModel):
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    task_id: str  # The task ID to which the event belongs
    agent_id: str  # The agent/role ID that triggered this event
    type: str  # Event type (such as THINKING / TOOL_CALL, etc.)
    content: str  # Event body content
    context: Optional[str] = None  # Optional, context summary
    tool: Optional[str] = None  # Optional, tool name used
    args: Optional[Dict[str, Any]] = None  # Optional, tool call parameters
    result: Optional[str] = None  # Optional, tool call result
    ts: float = Field(default_factory=lambda: time.time())  # Timestamp (default current time)
    meta: Optional[Dict[str, Any]] = Field(default_factory=dict)  # Optional, additional meta-information

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def to_text_blob(self) -> str:
        """Convert to JSON string blob for STM storage"""
        return json.dumps(
            self.model_dump(),
            ensure_ascii=False,
            indent=2
        )

    def to_summary_line(self) -> str:
        """Formatted as a simple summary line (for Reflection / debug)"""
        timestamp_str = time.strftime('%Y-%m-%d %H:%M:%S',
                                      time.localtime(self.ts))
        return f"[{self.type}] ({self.agent_id} @ {timestamp_str}): {self.content}"

    def event_to_item(
            self,
            lambdas: Tuple[float, float, float],
            mus: Tuple[float, float, float],
    ) -> MemoryItem:
        """Convert EventRecord into MemoryItem"""
        meta = dict(self.meta or {})
        meta.update({
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "context": self.context,
            "tool": self.tool,
            "args": self.args,
            "result": self.result,
        })
        return MemoryItem(
            mtype   = self.type,
            content = self.content,
            meta    = meta,
            layer   = "stm",
            lambdas = lambdas,
            mus     = mus,
            ts_acq  = self.ts,
            access  = 0,
        )

# ===================================================================
#                             CLASS: MemoryItem
# ===================================================================
class MemoryItem:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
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

        self.quality_score: float = 1.0
        self.privacy_score: float = 1.0
        self.value_score: float = 1.0
        self.relevance_score: float = 1.0
        self.episodic_id: str = self.meta.get('task_id')

    # ------------------------------------------------------------------ #
    #                       Internal Methods
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #

    # ---------- scoring ----------
    def forget_score(self) -> float:
        lambda1, lambda2, lambda3 = self.lambdas
        age = time.time() - self.ts_acq
        freq = self.access + 1
        redundancy = self.meta.get("redundancy", 0.0)
        value = self.value_score
        return lambda1 * math.log1p(age) + lambda2 / (freq * value) + lambda3 * redundancy

    def retain_score(self,
                     relevance: float = 1.0
                     ) -> float:
        mu1, mu2, mu3 = self.mus
        scarcity = self.meta.get("scarcity", 1.0)
        transfer = self.meta.get("transfer", 1.0)
        return mu1 * relevance + mu2 * scarcity + mu3 * transfer

    # ---------- serialization ----------
    def to_json(self) -> Dict[str, Any]:
        return {
            "mtype": self.mtype,
            "content": self.content,
            "meta": self.meta,
            "layer": self.layer,
            "ts_acq": self.ts_acq,
            "access": self.access,
            "quality_score": self.quality_score,
            "privacy_score": self.privacy_score,
            "value_score": self.value_score,
            "relevance_score": self.relevance_score,
            "episodic_id": self.episodic_id,
        }

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def from_json(data: Dict[str, Any],
                  lambdas,
                  mus
                  ) -> "MemoryItem":
        item = MemoryItem(
            data["mtype"],
            data["content"],
            data.get("meta", {}),
            data["layer"],
            cast(tuple[float, float, float], tuple(lambdas)),
            cast(tuple[float, float, float], tuple(mus)),
            ts_acq=data.get("ts_acq"),
            access=data.get("access", 0),
        )
        item.quality_score = data.get("quality_score", 1.0)
        item.privacy_score = data.get("privacy_score", 1.0)
        item.value_score = data.get("value_score", 1.0)
        item.relevance_score = data.get("relevance_score", 1.0)
        item.episodic_id = data.get("episodic_id", "None")

        return item

    def item_to_event(self) -> EventRecord:
        m = self.meta or {}
        return EventRecord(
            task_id=m.get("task_id", "task_default"),
            agent_id=m.get("agent_id", "agent_default"),
            type=self.mtype,
            content=self.content,
            context=m.get("context"),
            tool=m.get("tool"),
            args=m.get("args"),
            result=m.get("result"),
            ts=self.ts_acq,
            meta={k: v for k, v in m.items()
                  if k not in ("task_id", "agent_id", "context", "tool", "args", "result")},
        )