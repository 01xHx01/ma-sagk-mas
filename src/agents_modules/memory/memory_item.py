# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import math
import time
import logging
logger = logging.getLogger(__name__)
from typing import Any, Dict, Optional, Tuple, Literal
from pydantic import BaseModel, Field
from enum import Enum

# ===================================================================
#                   Environment & default constants
# ===================================================================
import logging
logger = logging.getLogger(__name__)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
class MsgRole(str, Enum):
    TASK = "task"
    FEEDBACK = "feedback"
    PROFILE_ADJUST = "profile_adjust"

# ===================================================================
#                             CLASS: MemoryItem
# ===================================================================
class MemoryItem(BaseModel):
    """
    Unified memory structure for STM, LTM, reflection, and action history.
    Designed for industrial automation agent scenarios.
    """

    # ---------- General Context ----------
    msg_role: MsgRole = Field(
        default=MsgRole.TASK,
        description="High-level intent for routing: task / feedback / profile_adjust",
        json_schema_extra={"example": "task"}
    )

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
    lambdas: Tuple[float, float, float, float] = Field(
        default=(0.001, 1.0, 0.1, 0.5),
        description="Forget parameters"
    )
    mus: Tuple[float, float, float, float] = Field(
        default=(1.0, 1.0, 1.0, 0.5),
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
        logger.debug("[MemoryItem] Updating scores for item: %s", self.content[:50] + ("..." if len(self.content) > 50 else ""))
        self.quality_score = self.compute_quality_score()
        self.value_score = self.compute_value_score()
        self.relevance_score = self.compute_relevance_score()
        self.forget_score = self.compute_forget_score()
        self.retain_score = self.compute_retain_score()
        logger.debug(
            "[MemoryItem] Scores updated — quality: %.3f, value: %.3f, relevance: %.3f, forget: %.3f, retain: %.3f",
            self.quality_score, self.value_score, self.relevance_score, self.forget_score, self.retain_score
        )


    def compute_forget_score(self) -> float:
        lambda1, lambda2, lambda3, lambda4 = self.lambdas

        age_days = (time.time() - self.ts) / 86400.0
        freq = self.access + 1
        redundancy = self.meta.get("redundancy", 0.0)
        scarcity = self.meta.get("scarcity", 1.0)
        value = self.value_score

        decay_term = lambda1 * (1 - math.exp(-0.2 * age_days))
        freq_term = lambda2 / (freq * value + 0.1)
        redundancy_term = lambda3 * redundancy
        scarcity_term = lambda4 * (1 - scarcity)

        score = decay_term + freq_term + redundancy_term + scarcity_term
        logger.debug(
            "[MemoryItem] Forget score computed — decay: %.3f, freq: %.3f, redundancy: %.3f, scarcity: %.3f, total: %.3f",
            decay_term, freq_term, redundancy_term, scarcity_term, score
        )
        return score

    def compute_retain_score(self, relevance: float = 1.0) -> float:
        mu1, mu2, mu3, mu4 = self.mus

        scarcity = self.meta.get("scarcity", 1.0)
        transfer = self.meta.get("transfer", 1.0)
        value = self.value_score
        importance = self.meta.get("importance", 0.5)

        score = mu1 * relevance + mu2 * scarcity + mu3 * transfer + mu4 * (value + importance) / 2
        logger.debug(
            "[MemoryItem] Retain score computed — relevance: %.3f, scarcity: %.3f, transfer: %.3f, value/importance: %.3f, total: %.3f",
            relevance, scarcity, transfer, (value + importance) / 2, score
        )
        return score

    def compute_quality_score(self) -> float:
        content_length = len(self.content.strip())
        entity_count = len(self.meta.get("entities", []))
        completeness_bonus = 1.0 if "intent" in self.meta else 0.5

        score = 0.3 * min(1.0, content_length / 80.0) \
              + 0.3 * min(1.0, entity_count / 3.0) \
              + 0.4 * completeness_bonus

        score = round(min(score, 1.0), 3)
        logger.debug(
            "[MemoryItem] Quality score computed — content_len: %d, entity_count: %d, completeness: %.1f, total: %.3f",
            content_length, entity_count, completeness_bonus, score
        )
        return score

    def compute_value_score(self) -> float:
        if "importance" in self.meta:
            score = float(self.meta["importance"])
        elif self.type in ["tool_call", "feedback", "error"]:
            score = 0.9
        elif "milestone" in self.content.lower():
            score = 0.8
        else:
            score = 0.5
        logger.debug("[MemoryItem] Value score computed — type: %s, score: %.3f", self.type, score)
        return score

    def compute_relevance_score(self) -> float:
        if "relevance" in self.meta:
            score = float(self.meta["relevance"])
        elif self.meta.get("task_id") == self.task_id:
            score = 0.9
        elif "intent" in self.meta:
            score = 0.8
        else:
            score = 0.5
        logger.debug("[MemoryItem] Relevance score computed — score: %.3f", score)
        return score

    def to_summary_line(self) -> str:
        ts_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.ts))
        summary = f"[{self.type}] ({self.agent_id} @ {ts_str}): {self.content}"
        logger.debug("[MemoryItem] Summary line generated: %s", summary)
        return summary

    # ------------------------------------------------------------------ #
    #                       Serialization
    # ------------------------------------------------------------------ #
    def to_json(self) -> Dict[str, Any]:
        data = self.model_dump()
        logger.debug("[MemoryItem] Serialized to JSON.")
        return data

    # ------------------------------------------------------------------ #
    #                       Utility Methods / Static Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def from_json(data: Dict[str, Any]) -> "MemoryItem":
        logger.debug("[MemoryItem] Deserialized from JSON.")
        return MemoryItem(**data)
