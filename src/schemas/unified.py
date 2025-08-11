"""
@File: unified$.py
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
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: AgentTaskIdentity
# ===================================================================
class AgentTaskIdentity(BaseModel):
    """
    General identification fields for a task or agent.
    Can be embedded into structures such as Context, Memory, or Learning modules.
    """

    agent_id: str = Field(
        ...,
        description="Unique identifier for the agent instance, e.g., 'robot_arm_1'"
    )
    task_id: Optional[str] = Field(
        ...,
        description="Unique ID for the task or sub-task"
    )
    task_type: Optional[str] = Field(
        ...,
        description="Type of task, e.g., 'welding', 'assembly', 'inspection'"
    )
    scenario: Optional[str] = Field(
        default=None,
        description="Tag representing the scene or production line area"
    )

    class Config:
        arbitrary_types_allowed = True

# ===================================================================
#                             CLASS: StrategyInfo
# ===================================================================
class StrategyInfo(BaseModel):
    """
    Context information about the current strategy (e.g., reasoning/planning).
    """
    registered_reasoners: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Register a set of available reasoners, which can be used for backtracking or debugging"
    )
    used_reasoner_name: Optional[str] = Field(
        default=None,
        description="Name of the actual reasoner applied"
    )
    used_reasoner_meta: Optional[Dict[str, float]] = Field(
        default_factory=dict,
        description="Weights or confidence for each reasoner candidate"
    )
    registered_planners: Optional[Dict[str, Any]] = Field(
        default=None,
        description="A set of registered available planners"
    )
    used_planner_name: Optional[str] = Field(
        default=None,
        description="Name of the actual planner applied"
    )
    used_planner_meta: Optional[Dict[str, float]] = Field(
        default_factory=dict,
        description="Weights or confidence for each planner candidate"
    )

# ===================================================================
#                             CLASS: ActionResult
# ===================================================================
class ActionResult(BaseModel):
    """
    Represents a single agent iteration of thought-action-feedback.
    """
    input: Optional[str] = Field(
        default=None,
        description="User input or other perception"
    )
    generated_plan: Optional[List[Dict]] = Field(
        default=None,
        description="Generated plan or action sequence"
    )

    thought: Optional[str] = Field(
        default=None,
        description="Inference or reasoning output from the agent"
    )
    action: Optional[dict] = Field(
        default=None,
        description="Executed action structure (including 'name' and 'params')"
    )
    result: Optional[dict] = Field(
        default=None,
        description="Execution result structure (e.g., success, error details, metrics)"
    )
