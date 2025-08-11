"""
@File: learning_schema$.py
@Author: 10045
@Date: 2025/7/20
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
from typing import Optional, List, Dict, Any, Literal, Union
from pydantic import BaseModel, Field

# ========== Internal Application Modules ==========
from .unified import AgentTaskIdentity, StrategyInfo, ActionResult
from .memory_item import MemoryItem

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: FewShotExample
# ===================================================================
class FewShotExample(BaseModel):
    scenario: str
    task_type: str
    strategy: str
    context_hint: Optional[str]
    example_input: str
    example_output: str
    error_type: Optional[str] = None
    correction_note: Optional[str] = None

# ===================================================================
#                             CLASS: LearningInput
# ===================================================================
class LearningInput(BaseModel):
    """
    Unified structure for Learning input.
    Used in all three learning stages, mainly for short-term learning.
    """
    identity: AgentTaskIdentity
    mode: Literal["immediate", "short_term", "long_term"]
    strategy_info: Optional[StrategyInfo] = None
    level: str = Field(
        ...,
        description="Reflection depth level: 'low', 'mid', or 'high'"
    )
    refined_fewshots: Optional[List[str]] = None
    execution: Optional[ActionResult] = None
    episodes: Optional[List[MemoryItem]] = None
    context_snips: Optional[List[str]] = Field(
        default_factory=list,
        description="Additional memory snippets, prompts, or environment details"
    )

# ===================================================================
#                             CLASS: FeedbackItem
# ===================================================================
class FeedbackItem(BaseModel):
    """
    Feedback on a single component (reasoner or planner).
    """
    name: str
    suggested_reward: float

# ===================================================================
#                             CLASS: MetaAdvice
# ===================================================================
class MetaAdvice(BaseModel):
    """
    Aggregated feedback for reasoning and planning modules.
    """
    reasoner_feedback: List[FeedbackItem]
    planner_feedback: List[FeedbackItem]
    notes: Optional[str] = None

# ===================================================================
#                             CLASS: MetaStrategyAdviceSchema
# ===================================================================
class MetaStrategyAdviceSchema(BaseModel):
    details: str
    suggestion: str
    meta_advice: MetaAdvice

# ===================================================================
#                             CLASS: ReflectionMeta
# ===================================================================
class ReflectionMeta(BaseModel):
    confidence: Optional[float] = Field(default=None)
    risk_level: Optional[str] = Field(default=None)
    additional_notes: Optional[str] = Field(default=None)

# ===================================================================
#                             CLASS: Reflection
# ===================================================================
class Reflection(BaseModel):
    level: Literal["low", "mid", "high"]
    target: Literal["action", "strategy", "meta"]
    details: str
    suggestion: str
    update_target: Optional[Literal["world_model", "reasoner", "planner", "meta_strategy"]] = None
    meta_advice: Optional[MetaAdvice] = None
    meta: Optional[ReflectionMeta] = None

# ===================================================================
#                             CLASS: FailureChainItem
# ===================================================================
class FailureChainItem(BaseModel):
    reason: str
    correction: str

# ===================================================================
#                             CLASS: FailureAnalysisSchema
# ===================================================================
class FailureAnalysisSchema(BaseModel):
    failure_chain: List[FailureChainItem]
    suggested_strategy: str
    meta_advice: str

# ===================================================================
#                             CLASS: CognitionReflectionSchema
# ===================================================================
class CognitionReflectionSchema(BaseModel):
    level: Literal["low", "mid", "high"]
    target: Literal["action", "strategy", "meta"]
    details: str
    suggestion: str
    update_target: Optional[Literal["world_model", "reasoner", "planner", "meta_strategy"]] = None
    meta: Optional[ReflectionMeta] = None

# ===================================================================
#                             CLASS: WorldModelCorrectionPayload
# ===================================================================
class WorldModelCorrectionPayload(BaseModel):
    action_name: str
    cognition_reflection: CognitionReflectionSchema
    memory_item: Optional[Dict[str, Any]] = None

class PlanningReflection(BaseModel):
    """
    Reflection on planning-level issues and suggestions.
    """

    issue: str         # e.g., "Unclear subtask dependencies"
    suggestion: str    # e.g., "Consider task order during planning"

class ReasoningReflection(BaseModel):
    """
    Reflection on reasoning-level issues and improvement prompts.
    """

    issue: str         # e.g., "Logical gap between steps"
    suggestion: str    # e.g., "Write out each reasoning step explicitly"

class MidLevelReflectionOutput(BaseModel):
    planning_reflection: Optional[PlanningReflection] = None
    reasoning_reflection: Optional[ReasoningReflection] = None
    wm_update: Optional[List[WorldModelCorrectionPayload]] = None
    notes: Optional[str] = None

# ===================================================================
#                             CLASS: ShortTermLearningOutput
# ===================================================================
class ShortTermLearningOutput(BaseModel):
    """
    Unified structure for Learning output.
    Compatible with:
      - Immediate learning (e.g., few-shot prompting)
      - Short-term learning (episodic memory, reflection, correction)
      - Long-term learning (summarization, procedural knowledge)
    """

    mode: Literal["immediate", "short_term", "long_term"] = Field(
        ...,
        description="Learning mode: 'immediate', 'short_term', or 'long_term'"
    )
    wm_update: Optional[List[WorldModelCorrectionPayload]] = Field(
        default=None,
        description="Instructions to update world model based on reflection"
    )
    planning_reflection: Optional[PlanningReflection] = Field(
        default=None,
        description="Reflection related to planning deficiencies or advice"
    )
    reasoning_reflection: Optional[ReasoningReflection] = Field(
        default=None,
        description="Reflection related to reasoning errors or improvements"
    )
    notes: Optional[str] = Field(
        default=None,
        description="Supplementary notes, summaries, or reflection prompts"
    )

# ===================================================================
#                             CLASS: LongTermSummarySchema
# ===================================================================
class ProceduralStep(BaseModel):
    name: str
    description: str
    tool: Optional[str] = None
    args: Optional[Dict[str, Any]] = Field(default_factory=dict)
    conditions: Optional[Dict[str, Any]] = Field(default_factory=dict)

class ProcedureMeta(BaseModel):
    name: str
    goal: str
    tags: List[str]
    context: str
    task_id: str
    version: str = "v1"

class ProceduralMemoryBlock(BaseModel):
    procedure_meta: ProcedureMeta
    steps: List[ProceduralStep]

class LongTermLearningOutput(BaseModel):
    long_term_item: Optional[Union[MemoryItem, Dict[str, Any]]] = Field(
        default=None,
        description="Summarized long-term memory item, ready for LTM storage"
    )
    meta_strategy_suggestion: MetaStrategyAdviceSchema = Field(
        ...,
        description="Strategy improvement suggestions, used to adjust Reasoner / Planner weights"
    )
    procedural_steps: Optional[List[ProceduralMemoryBlock]] = Field(
        default=None,
        description="Structured procedure blocks for procedural memory"
    )
    notes: Optional[str] = Field(
        default=None,
        description="Additional summary, suggestions, failure mode notes, etc."
    )
