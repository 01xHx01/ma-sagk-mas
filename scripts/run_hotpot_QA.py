"""
@File: run_hotpot_QA$.py
@Author: 10045
@Date: 2025/8/3
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging

# ========== Third-Party Packages ==========
import asyncio
import difflib
from datasets import load_dataset

# ========== Internal Application Modules ==========
from src.agents.agent_langchain_benchmarks_full_stack import GeneralAgent          # full agent
from src.agents_modules.action_system.action_system_base import ActionSystem
from src.agents_modules.profiling import Profile, BasicInfo, PsychTraits, \
    CooperationStyle, RiskTolerance, CommunicationStyle
from src.utils.experiment.experiment_logger import (
    ExperimentLogger,
    MetricSnapshot,
)
from config import BASE_DIR

# ===================================================================
#                             ENVIRONMENT
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             CONSTANTS
# ===================================================================

# ===================================================================
#                             UTILS
# ===================================================================

# ===================================================================
#                             METHOD
# ===================================================================
def build_profile(toolkit: dict) -> Profile:
    return Profile(
        basic=BasicInfo(
            name="HotPotAgent",
            role="qa_agent",
            capabilities=list(toolkit.keys()),
            description="GeneralAgent for multi-hop QA on HotPotQA",
        ),
        psych=PsychTraits(
            cooperation=CooperationStyle.COOPERATIVE,
            risk_tolerance=RiskTolerance.MEDIUM,
            exploration_rate=0.3,
            communication=CommunicationStyle.CONCISE,
        )
    )

def normalize_answer(s: str) -> str:
    return ''.join(filter(str.isalnum, s.lower()))

def exact_match(pred: str, gold: str) -> bool:
    return normalize_answer(pred) == normalize_answer(gold)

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
