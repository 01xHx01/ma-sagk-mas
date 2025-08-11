"""
@File: converter$.py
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
from typing import Dict, Any, Optional

# ========== Internal Application Modules ==========
from .context_schema import ContextSchema
from .learning_schema import LearningOutput, LearningInput
from .unified import AgentTaskIdentity, StrategyInfo, ActionResult
from .metrics_schema import IndustrialFeedbackMetrics
from .memory_item import MemoryItem

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             METHOD: context_to_learning_input
# ===================================================================
def context_to_learning_input(
    ctx: ContextSchema,
    *,
    level: str,
    strategy: str,
    used_reasoner: str,
    used_planner: str,
    reasoner_weights: Dict[str, float],
    planner_weights: Dict[str, float],
) -> LearningInput:
    return LearningInput(
        identity=ctx.identity,
        strategy_info=StrategyInfo(
            strategy=strategy,
            used_reasoner_name=used_reasoner,
            used_planner_name=used_planner,
        ),
        execution=ctx.execution or ActionResult(),
        level=level,
        reasoner_weights=reasoner_weights,
        planner_weights=planner_weights,
    )

# ===================================================================
#                             METHOD: learning_output_to_memory_item
# ===================================================================
def learning_output_to_memory_item(output: LearningOutput) -> MemoryItem:
    item_dict = output.episodic_item
    if isinstance(item_dict, MemoryItem):
        return item_dict
    return MemoryItem(**item_dict)

# ===================================================================
#                             METHOD: memory_to_context
# ===================================================================
def memory_to_context(mem: MemoryItem) -> ContextSchema:
    identity = AgentTaskIdentity(
        agent_id=mem.agent_id,
        task_id=mem.task_id,
        task_type=mem.meta.get("task_type", "default"),
        scenario=mem.meta.get("scenario"),
    )

    execution = ActionResult(
        thought=mem.content,
        action={"name": mem.tool, "params": mem.args or {}},
        result={
            "success": mem.status == "success",
            "error": mem.result,
            "metrics": mem.meta.get("metrics", {})
        }
    )

    return ContextSchema(
        identity=identity,
        execution=execution,
        context_snips=[mem.content],
        memory_context={},
        predicted_states={},
        current_subtask=None,
        last_reflection=mem.meta.get("last_reflection"),
        short_term_summary=mem.meta.get("short_term_summary"),
        meta_strategy_advice=mem.meta.get("meta_strategy_advice"),
    )

# ===================================================================
#                             METHOD: learning_input_to_context
# ===================================================================
def learning_input_to_context(input_data: LearningInput) -> ContextSchema:
    return ContextSchema(
        identity=input_data.identity,
        execution=input_data.execution,
        context_snips=[],
        memory_context={},
        predicted_states={},
        current_subtask=None,
        last_reflection=None,
        short_term_summary=None,
        meta_strategy_advice=None,
        reasoning_chain=[],
        external_hints=[],
        plan_constraints=None,
        success_flag=input_data.execution.result.get("success") if input_data.execution.result else None,
        error_info=input_data.execution.result.get("error") if input_data.execution.result else None,
        reward_score=None
    )

# ===================================================================
#                             METHOD: extract_metrics_from_action_result
# ===================================================================
def extract_metrics_from_action_result(execution: ActionResult) -> Optional[IndustrialFeedbackMetrics]:
    if not execution.result:
        return None
    metrics_raw = execution.result.get("metrics", {})
    try:
        return IndustrialFeedbackMetrics(**metrics_raw)
    except Exception:
        return None

# ===================================================================
#                             METHOD: embed_metrics_into_action_result
# ===================================================================
def embed_metrics_into_action_result(execution: ActionResult, metrics: IndustrialFeedbackMetrics) -> ActionResult:
    if execution.result is None:
        execution.result = {}
    execution.result["metrics"] = metrics.model_dump()
    return execution
