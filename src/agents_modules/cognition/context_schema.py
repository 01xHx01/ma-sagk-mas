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
from typing import Any, Dict, Optional, List
from pydantic import BaseModel, Field

# ===================================================================
#                             CLASS: ContextSchema
# ===================================================================
class ContextSchema(BaseModel):
    task_type: Optional[str] = Field(default="default", description="Task type tags for context grouping")
    scenario: Optional[str] = Field(default=None, description="Specific scenario label")
    task_id: Optional[str] = Field(default=None, description="Unique task identifier")
    context_snips: List[str] = Field(default_factory=list, description="Additional memory or knowledge snippets")
    memory_context: Dict[str, List[str]] = Field(default_factory=dict, description="Retrieved memory context (semantic or episodic)")
    predicted_states: Dict[str, dict] = Field(default_factory=dict, description="Predicted world model states")
    current_subtask: Optional[Dict[str, Any]] = Field(default=None, description="Details of the current subtask or action step")

    # ---------- Learning-specific fields ---------- #
    last_reflection: Optional[Dict[str, Any]] = Field(default=None, description="Last reflection result from learning module")
    short_term_summary: Optional[str] = Field(default=None, description="Short-term summary or correction notes")
    meta_strategy_advice: Optional[Dict[str, Any]] = Field(default=None, description="Advice to adjust meta-strategies (reasoner/planner weights)")

    # ---------- Reasoning-specific fields ---------- #
    reasoning_chain: List[str] = Field(default_factory=list, description="Historical reasoning chain or intermediate steps")
    external_hints: List[str] = Field(default_factory=list, description="External hints or constraints for reasoning")

    # ---------- Planning-specific fields ---------- #
    plan_constraints: Optional[Dict[str, Any]] = Field(default=None, description="Optional constraints for planning (e.g., priority, dependencies)")

    # ---------- Global feedback tracking ---------- #
    success_flag: Optional[bool] = Field(default=None, description="Indicates success or failure of the current task")
    error_info: Optional[str] = Field(default=None, description="Error or failure reason description")
    reward_score: Optional[float] = Field(default=None, description="Final computed reward for the task")
