"""
@File: metrics$.py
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
from typing import Dict, List

# ===================================================================
#                             METHOD
# ===================================================================
def compute_metrics(actions: List[dict], plan_steps: List[dict], success: bool) -> Dict[str, float]:
    step_efficiency = len(plan_steps) / max(len(actions), 1)
    tool_accuracy = sum(1 for a in actions if a["result"].get("success")) / max(len(actions), 1)
    metrics = {
        "step_efficiency": step_efficiency,
        "tool_accuracy": tool_accuracy,
        "task_success": 1.0 if success else 0.0
    }
    return metrics
