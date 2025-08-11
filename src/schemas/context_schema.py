"""
@File: context_schema$.py
@Author: 10045
@Date: 2025/7/8
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

# ========== Internal Application Modules ==========
from .unified import AgentTaskIdentity, ActionResult
from .learning_schema import MetaAdvice

# ===================================================================
#                             CLASS: ContextSchema
# ===================================================================
class ContextSchema(BaseModel):
    """
    Cognitive context structure for an agent during a task cycle.
    Used by Reasoning, Planning, and Learning modules.
    Can be restored from memory or initialized at task start.
    """

    # -------- Identity -------- #
    identity: AgentTaskIdentity = Field(
        ...,
        description="Unified identifier for the task and agent"
    )
    execution: Optional[ActionResult] = Field(
        default=None,
        description="Previous thought-action-feedback triplet"
    )

    # -------- Contextual Knowledge -------- #
    context_snips: List[str] = Field(
        default_factory=list,
        description="Additional memory snippets, prompts, or environment details"
    )
    memory_context: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Context retrieved from long-term memory"
    )
    predicted_states: Dict[str, dict] = Field(
        default_factory=dict,
        description="Predicted states from world model"
    )
    current_subtask: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Description, goals, and parameters of the current subtask"
    )

    # -------- Learning Module -------- #
    last_reflection: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Latest reflection results"
    )
    short_term_summary: Optional[str] = Field(
        default=None,
        description="Summary of short-term memory content"
    )
    meta_strategy_advice: Optional[MetaAdvice] = Field(
        default=None,
        description="Feedback for adjusting reasoning/planning weights"
    )

    # -------- Reasoning Module -------- #
    reasoning_chain: List[str] = Field(
        default_factory=list,
        description="History of reasoning steps"
    )
    external_hints: List[str] = Field(
        default_factory=list,
        description="External hints provided by user or system"
    )

    # -------- Planning Module -------- #
    plan_constraints: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Constraints such as dependencies, priorities, or resource limits"
    )

    # -------- Execution Feedback -------- #
    success_flag: Optional[bool] = Field(
        default=None,
        description="Indicates whether the task was completed successfully"
    )
    error_info: Optional[str] = Field(
        default=None,
        description="Information about failure reason, if any"
    )
    reward_score: Optional[float] = Field(
        default=None,
        description="Final reward score, possibly inferred from industrial metrics or meta-evaluation"
    )