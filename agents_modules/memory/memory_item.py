# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import math
import time
from typing import Any, Dict, Optional, Tuple, Literal
from pydantic import BaseModel, Field

# ========== Internal Application Modules ==========

# ===================================================================
#                             CLASS: MemoryItem
# ===================================================================
class MemoryItem(BaseModel):
    """
    Unified memory structure for STM, LTM, reflection and action history.
    Designed for industrial automation agent scenarios.
    """

    # ---------- General Context ----------
    agent_id: str = Field(
        ...,
        description="Executing agent name",
        json_schema_extra={"example": "robot_arm_1"}
    )
    task_id: str = Field(
        ...,
        description="Task/session ID",
    )
    episodic_id: Optional[str] = Field(
        None,
        description="Episodic grouping ID",
        json_schema_extra={"example": "task_001_1"}
    )
    type: str = Field(
        ...,
        description="Event type: e.g. dialogue, tool_call, feedback",
        json_schema_extra={"example": "control_action"}
    )
    content: str = Field(
        ...,
        description="Main content summary",
        json_schema_extra={"example": "Arm moved to target position."}
    )
    context: Optional[str] = Field(
        None,
        description="Optional high-level context",
        json_schema_extra={"example": "alignment_phase"}
    )
    ts: float = Field(
        default_factory=lambda: time.time(),
        description="Timestamp",
        json_schema_extra={"example": 1722023456.0})

    # ---------- Action / Tool Fields ----------
    tool: Optional[str] = Field(
        None,
        description="Tool used (if applicable)",
        json_schema_extra={"example": "arm.move_to"}
    )
    args: Optional[Dict[str, Any]] = Field(
        default_factory=dict,
        description="Tool parameters",
        json_schema_extra={"example": {"x": 12, "y": 5}}
    )
    result: Optional[str] = Field(
        None,
        description="Tool execution result",
        json_schema_extra={"example": "ok"}
    )

    # ---------- Feedback / Source ----------
    source: Optional[str] = Field(
        None,
        description="Source system (e.g. PLC, sensor, HMI)",
        json_schema_extra={"example": "sensor_42"})
    status: Optional[str] = Field(
        None,
        description="Execution status",
        json_schema_extra={"example": "success"}
    )
    feedback_type: Optional[Literal["positive", "negative", "neutral"]] = Field(
        None,
        json_schema_extra={"example": "positive"}
    )
    confidence: Optional[float] = Field(
        None,
        description="Classification/confidence score",
        json_schema_extra={"example": 0.92}
    )
    entity: Optional[str] = Field(
        None,
        description="Target object or station",
        json_schema_extra={"example": "part_1234"}
    )

    # ---------- Memory Control Fields ----------
    layer: Optional[str] = Field(
        "STM",
        description="Storage layer (STM/LTM/Chunk)",
        json_schema_extra={"example": "STM"})
    access: int = Field(
        0,
        description="Access count (read/use frequency)",
    )

    # ---------- Scoring Parameters ----------
    lambdas: Tuple[float, float, float] = Field(
        default=(0.001, 1.0, 0.1),
        description="Forget parameters"
    )
    mus: Tuple[float, float, float] = Field(
        default=(1.0, 1.0, 1.0),
        description="Retain parameters"
    )

    quality_score: float = Field(
        1.0,
        description="Semantic quality"
    )
    privacy_score: float = Field(
        1.0,
        description="Privacy safety"
    )
    value_score: float = Field(
        1.0,
        description="Agent utility"
    )
    relevance_score: float = Field(
        1.0,
        description="Task relevance"
    )
    forget_score: float = Field(
        0.0,
        description="Forgetting tendency (higher = more forgettable)"
    )
    retain_score: float = Field(
        0.0,
        description="Retention tendency (higher = more valuable)"
    )

    # ---------- Other supplementary fields ----------
    meta: Dict[str, Any] = Field(
        default_factory=dict,
        json_schema_extra={"example": {"importance": 0.9}}
    )

    # ------------------------------------------------------------------ #
    #                       Scoring
    # ------------------------------------------------------------------ #
    def update_item_scores(self):
        self.quality_score = self.compute_quality_score()
        self.value_score = self.compute_value_score()
        self.relevance_score = self.compute_relevance_score()
        self.forget_score = self.compute_forget_score()
        self.retain_score = self.compute_retain_score()

    def compute_forget_score(self) -> float:
        lambda1, lambda2, lambda3 = self.lambdas
        age = time.time() - self.ts
        freq = self.access + 1
        redundancy = self.meta.get("redundancy", 0.0)
        value = self.value_score
        return lambda1 * math.log1p(age) + lambda2 / (freq * value) + lambda3 * redundancy

    def compute_retain_score(self, relevance: float = 1.0) -> float:
        mu1, mu2, mu3 = self.mus
        scarcity = self.meta.get("scarcity", 1.0)
        transfer = self.meta.get("transfer", 1.0)
        return mu1 * relevance + mu2 * scarcity + mu3 * transfer

    def compute_quality_score(self) -> float:
        content_length = len(self.content.strip())
        entity_count = len(self.meta.get("entities", []))
        completeness_bonus = 1.0 if "intent" in self.meta else 0.5
        score = 0.3 * min(1.0, content_length / 80.0) \
              + 0.3 * min(1.0, entity_count / 3.0) \
              + 0.4 * completeness_bonus
        return round(min(score, 1.0), 3)

    def compute_value_score(self) -> float:
        if "importance" in self.meta:
            return float(self.meta["importance"])
        if self.type in ["tool_call", "feedback", "error"]:
            return 0.9
        if "milestone" in self.content.lower():
            return 0.8
        return 0.5

    def compute_relevance_score(self) -> float:
        if "relevance" in self.meta:
            return float(self.meta["relevance"])
        if self.meta.get("task_id") == self.task_id:
            return 0.9
        if "intent" in self.meta:
            return 0.8
        return 0.5

    def to_summary_line(self) -> str:
        ts_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.ts))
        return f"[{self.type}] ({self.agent_id} @ {ts_str}): {self.content}"

    # ------------------------------------------------------------------ #
    #                       Serialization
    # ------------------------------------------------------------------ #
    def to_json(self) -> Dict[str, Any]:
        return self.model_dump()

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def from_json(data: Dict[str, Any]) -> "MemoryItem":
        return MemoryItem(**data)
