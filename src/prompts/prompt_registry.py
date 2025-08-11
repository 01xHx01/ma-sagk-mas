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
#                             CLASS: Agent
# ===================================================================
ENRICH_MEMORY_PROMPT = load_prompt("agent/enrich_memory_prompt_v1.yaml")
ASSEMBLE_PROMPT_TEXT = load_prompt("agent/assemble_prompt_text.yaml")
ASSEMBLE_PROMPT_PDDL = load_prompt("agent/assemble_prompt_pddl.yaml")
ASSEMBLE_PROMPT_PLAN = load_prompt("agent/assemble_prompt_plan.yaml")
ASSEMBLE_PROMPT_CLASSIFY = load_prompt("agent/assemble_prompt_classify.yaml")
MyJoghurt_FEEDBACK_PROMPT = load_prompt("agent/my_Joghurt_feedback_prompt.yaml")
# ===================================================================
#                             CLASS: World model
# ===================================================================
STATE_UPDATE_PROMPT = load_prompt("world_model/state_update_v1.yaml")
STATE_EXTRACTION_PROMPT = load_prompt("world_model/state_extraction_v1.yaml")
TRANSITION_EXTRACTION_PROMPT = load_prompt("world_model/transition_extraction_v1.yaml")
# ===================================================================
#                             CLASS: Cognition
# ===================================================================

# ========== Planning ==========
LEAST_TO_MOST_PROMPT = load_prompt("planning/planning_least_to_most_decompose_v1.yaml")
#LEAST_TO_MOST_PROMPT = load_prompt("planning/planning_least_to_most_decompose_v2.yaml")
FEW_SHOT_PROMPT = load_prompt("planning/planning_few_shot_decompose_v1.yaml")
COT_DECOMPOSE_PROMPT = load_prompt("planning/planning_cot_decompose_v1.yaml")
FAST_MINIMAL_PROMPT = load_prompt("planning/planning_fast_minimal_decompose_v1.yaml")
GOT_PROMPT = load_prompt("planning/planning_GoT_decompose_v1.yaml")
GOT_ASSEMBLE_PROMPT = load_prompt("planning/got_assemble_prompt_v1.yaml")
SELF_REFINE_PROMPT = load_prompt("planning/planning_self_refine_decompose_v1.yaml")
CONSTRAINT_DRIVEN_PROMPT = load_prompt("planning/planning_constraint_driven_decompose_v1.yaml")

# ========== Learning ==========
LOW_REFLECTION_PROMPT = load_prompt("learning/learning_low_level_reflection_v1.yaml")
CORRECTION_PAYLOAD_PROMPT = load_prompt("learning/learning_low_level_correction_payload_v1.yaml")
MID_FAILURE_ANALYSIS_PROMPT = load_prompt("learning/learning_mid_level_failure_analysis_v1.yaml")
META_STRATEGY_PROMPT = load_prompt("learning/learning_high_level_meta_strategy_v1.yaml")
IMMEDIATE_FEWSHOT_PROMPT = load_prompt("learning/learning_immediate_fewshot_v1.yaml")
LONG_TERM_SUMMARY_PROMPT = load_prompt("learning/learning_long_term_summary_v1.yaml")

# ========== Reasoning ==========
COT_REASONING_PROMPT = load_prompt("reasoning/reasoning_cot_prompt_v1.yaml")
TOT_REASONING_PROMPT = load_prompt("reasoning/reasoning_tot_prompt_v1.yaml")

# ===================================================================
#                             Utils
# ===================================================================
SCENARIO_NAME_GENERATE_PROMPT = load_prompt("utils/scenario_name_generate_v1.yaml")
SCENARIO_SIMILARITY_DETERMINE_PROMPT = load_prompt("utils/scenario_similarity_determine_v1.yaml")