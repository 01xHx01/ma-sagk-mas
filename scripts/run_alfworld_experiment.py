"""
@File: run_alfworld_experiment$.py
@Author: 10045
@Date: 2025/7/23
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging

# ========== Third-Party Packages ==========
from alfworld_agent import create_alfworld_agent

# ========== Internal Application Modules ==========
from src.utils.experiment import ExperimentLogger
from src.utils import compute_metrics

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================

# ===================================================================
#                             METHOD
# ===================================================================
async def run_reasoning_once(agent, task, strategy="react"):
    task_id = agent.logger.start_task(task)

    planner, steps = agent.cognition.plan(task, "alfworld", {}, agent.action_sys.action_registry)
    agent.logger.log_plan(task_id, planner, steps)

    success = True
    for step in steps:
        reasoning = agent.cognition.reason("alfworld", step.get("description", task), {}, override_strategy=strategy)
        agent.logger.log_reasoning(task_id, reasoning["strategy"], reasoning["thought"], reasoning["decision"])

        action = step["action"]
        params = step.get("params", {})
        result = agent.action_sys.execute_action(action, params)
        agent.logger.log_action(task_id, action, params, result)

        if not result.get("success"):
            success = False
            break

    log = agent.logger._get_log(task_id)
    metrics = compute_metrics(log["actions"], log["plan"]["steps"], success)
    agent.logger.log_result(task_id, success)
    agent.logger.log_metrics(task_id, metrics)
    agent.logger.save()

async def run_all():
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-3.5-turbo")
    agent = create_alfworld_agent(llm)
    agent.logger = ExperimentLogger("logs/alfworld_react.jsonl")

    for task in EXPERIMENT_TASKS:
        await run_reasoning_once(agent, task, strategy="react")

# ===================================================================
#                             CLASS: ClassName
# ===================================================================

# ------------------------------------------------------------------ #
#                       Constructor
# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
#                       Public API Methods
# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
#                       Internal Methods
# ------------------------------------------------------------------ #

# ---------- ... ----------

# ~~~~~~ ... ~~~~~~

# >>>>>> ... <<<<<<

# ------------------------------------------------------------------ #
#                       Utility Methods / Static Helpers
# ------------------------------------------------------------------ #

# ===================================================================
#                             MAIN
# ===================================================================
