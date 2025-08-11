"""
@File: agent$.py
@Author: 10045
@Date: 2025/8/2
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
from typing import Annotated, Optional, Literal, Union, TypedDict, Any, Dict, List
from pydantic import BaseModel, Field

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class AgentState(TypedDict, total=False):
    """TypedDict schema for LangGraph state – one key == one channel.
    Add/extend fields as your graph evolves, but keep **one value per key** rule."
    """
    profile_prompt: str
    input: str
    perception_item: Any
    world_state: Dict[str, Any]
    perceive_predicted_states: Dict[str, Any]
    _route_key: str
    status: str
    loop_count: int
    last_planner: str
    planned_subtasks: List[Dict[str, Any]]
    last_reasoner: str
    detailed_subtasks: List[Dict[str, Any]]
    current_detailed_subtask: Dict[str, Any]
    decision_step: str
    decision_params: Dict[str, Any]
    intermediate_steps: List[Dict[str, Any]]
    memory_context: Dict[str, Any]
    action_result: Dict[str, Any]
    current_subtask: Dict[str, Any]
    current_thought: str
    experiment_metrics: Dict[str, Any]
    mental_state: Dict[str,Any]
    assembled_result: Dict[str, Any]
    pending_subtasks: List[Dict[str, Any]]
    scenario: str
    tool_trace: List[Dict[str, Any]]
    final_output: Optional[Any]
    pending_feedback: Optional[Any]
    feedback_item: Optional[Any]

class TextAnswerOutput(BaseModel):
    execution_mode: Literal["text"] = Field(
        default="text",
        description="Must be 'text' for text QA tasks"
    )
    answer: str = Field(
        ...,
        description="Final natural language answer to the question"
    )
    tool_call_sequence: Optional[List[str]] = Field(
        default=None,
        description="Optional: sequence of tool names used, used for benchmark scoring"
    )
class GSM8KAnswerOutput(BaseModel):
    execution_mode: Literal["text"] = Field(
        default="text",
        description="Must be 'text' for text QA tasks"
    )
    answer: str = Field(
        ...,
        description="Final **integer** answer, without spaces, units, or explanations"
    )
    tool_call_sequence: Optional[List[str]] = Field(
        default=None,
        description="Optional: sequence of tool names used, used for benchmark scoring"
    )

class PDDLAnswerOutput(BaseModel):
    execution_mode: Literal["pddl"] = Field(
        default="pddl",
        description="Indicates PDDL-based execution mode"
    )
    answer: str = Field(
        ...,
        description="Natural language summary or high-level explanation of the plan"
    )
    pddl_plan: str = Field(
        ...,
        description="PDDL plan text starting with (:init ... ) and (:goal ... ) etc."
    )

class FinalSubtaskSchema(BaseModel):
    description: str = Field(..., description="Description of the subtask")
    estimated_steps: int = Field(..., description="Estimated steps needed to complete")
    dependencies: List[str] = Field(default_factory=list, description="Optional list of subtask dependencies")
    step: str = Field(..., description="Executable action step name")
    params: Dict[str, Any] = Field(default_factory=dict, description="Params for action")
    meta: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Metadata for strategy, risk, etc.")

class FinalPlanSchema(BaseModel):
    execution_mode: Literal["plan"] = Field(
        default="plan",
        description="Structured agent-style subtask planning"
    )
    answer: Optional[str] = Field(
        default=None,
        description="Optional summary or high-level explanation of plan"
    )
    subtasks: List[FinalSubtaskSchema]

class TaskTypeClassifierOutput(BaseModel):
    execution_mode: Literal["text", "pddl", "plan"] = Field(..., description="The task output mode")

class MetaScoreSchema(BaseModel):
    redundancy: float = Field(default=0.0, ge=0.0, le=1.0)
    scarcity: float = Field(default=1.0, ge=0.0, le=1.0)
    transfer: float = Field(default=1.0, ge=0.0, le=1.0)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    relevance: float = Field(default=0.5, ge=0.0, le=1.0)
    entities: List[str] = Field(default_factory=list)
    intent: str = Field(default="")
