"""
@File: promp_registry$.py
@Author: 10045
@Date: 2025/7/9
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import yaml
import os

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
PROMPT_DIR = os.path.dirname(__file__)

# ===================================================================
#                             METHOD
# ===================================================================
def load_prompt(file_path: str) -> str:
    full_path = os.path.join(PROMPT_DIR, file_path)
    with open(full_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["template"]

# ===================================================================
#                             CLASS: World model
# ===================================================================
STATE_UPDATE_PROMPT = load_prompt("world_model/state_update_v1.yaml")

# ===================================================================
#                             CLASS: Cognition
# ===================================================================

# ========== Learning ==========
SHORT_TERM_REFLECTION_PROMPT = load_prompt("learning/short_term_reflection_v1.yaml")
CORRECTION_PAYLOAD_PROMPT = load_prompt("learning/low_level_correction_payload_v1.yaml")
MID_FAILURE_ANALYSIS_PROMPT = load_prompt("learning/mid_level_failure_analysis_v1.yaml")
META_STRATEGY_PROMPT = load_prompt("learning/high_level_meta_strategy_v1.yaml")
IMMEDIATE_FEWSHOT_PROMPT = load_prompt("learning/immediate_fewshot_v1.yaml")
LONG_TERM_SUMMARY_PROMPT = load_prompt("learning/long_term_summary_v1.yaml")

# ===================================================================
#                             Utils
# ===================================================================
SCENARIO_NAME_GENERATE_PROMPT = load_prompt("utils/scenario_name_generate_v1.yaml")
SCENARIO_SIMILARITY_DETERMINE_PROMPT = load_prompt("utils/scenario_similarity_determine_v1.yaml")