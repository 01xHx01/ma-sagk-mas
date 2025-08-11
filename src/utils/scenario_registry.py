"""
@File: scenario_registry.py$.py
@Author: 10045
@Date: 2025/7/7
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json, os
import time
from difflib import SequenceMatcher
from typing import Dict, Callable, List, Optional, Any
from pydantic import BaseModel, Field

# ========== Third-Party Packages ==========
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import PromptTemplate

# ========== Internal Application Modules ==========
from src.prompts.prompt_registry import (
    SCENARIO_NAME_GENERATE_PROMPT,
    SCENARIO_SIMILARITY_DETERMINE_PROMPT
)
from src.utils.deepseek_llm import DeepSeekLLM
from config import (
    SCENARIO_REGISTRY_DEFAULT_CFG
)

# ===================================================================
#                     ENVIRONMENT & INITIALIZATION
# ===================================================================
import logging
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
class ScenarioNameOutput(BaseModel):
    """Pydantic schema for parsing LLM-generated scenario name.

    Attributes:
        scenario_name (str): A short, clear scenario identifier in strict snake_case format,
            containing no more than 3 words joined by underscores, no spaces, or special characters.
    """
    scenario_name: str = Field(description=(
        "A short, clear scenario identifier in strict snake_case format "
        "(e.g., 'industrial_line' or 'robot_assembly'). "
        "Must contain no more than 3 words combined into snake_case. "
        "Should not contain spaces, special characters, or be a sentence."
    ))

class SameScenarioOutput(BaseModel):
    """Pydantic schema for parsing LLM response indicating scenario similarity.

    Attributes:
        answer (str): Must be 'YES' or 'NO' indicating whether two scenarios are the same.
    """
    answer: str = Field(description="Must be YES or NO")

def extract_content(out: Any) -> str:
    """Extract content from an LLM response object or fallback to string.

    Args:
        out: An object that may contain a `content` attribute or be any type convertible to string.

    Returns:
        str: Extracted content as string.
    """
    return out.content if hasattr(out, "content") else str(out)

def _generate_scenario_name_via_llm(
    llm,
    task_desc: str,
) -> str:
    """Generate a normalized scenario name using an LLM, with fallback.

    This function sends a formatted prompt to the LLM to produce a short snake_case name for a given task.
    If LLM is unavailable or fails, it falls back to a simple normalized string.

    Args:
        llm: LLM object supporting `invoke(prompt)` method. If None, fallback naming logic is used.
        task_desc: Description of the scenario or task.

    Returns:
        str: Normalized scenario name (snake_case, lowercase).
    """
    if llm is None:
        fallback_name = task_desc.strip().lower().replace(" ", "_")[:30]
        logger.warning("[ScenarioRegistry] No LLM provided, using fallback: %s", fallback_name)
        return fallback_name

    schema_parser = PydanticOutputParser(pydantic_object=ScenarioNameOutput)
    max_retries = 3
    attempt = 0

    while attempt < max_retries:
        try:
            prompt = PromptTemplate(
                template=SCENARIO_NAME_GENERATE_PROMPT,
                input_variables=["task_desc", "format_instructions"],
                partial_variables={"format_instructions": schema_parser.get_format_instructions()}
            )
            formatted_prompt = prompt.format_prompt(
                task_desc=task_desc,
            )
            logger.info("[ScenarioRegistry] Sending prompt to LLM: %s", formatted_prompt)

            raw_reply = llm.invoke(formatted_prompt)
            logger.info("[ScenarioRegistry] Raw LLM response: %s", raw_reply)

            parsed = schema_parser.parse(extract_content(raw_reply))
            logger.info("[ScenarioRegistry] LLM scenario naming attempt %d successful.", attempt + 1)

            clean_name = parsed.scenario_name.strip().lower().replace(" ", "_")
            return clean_name

        except Exception as e:
            attempt += 1
            logger.warning("[ScenarioRegistry] LLM scenario naming attempt %d failed: %s", attempt, e)

            if attempt < max_retries:
                time.sleep(1)  # Optional: Wait before retrying

    # Fallback if all retries fail
    fallback_name = task_desc.strip().lower().replace(" ", "_")[:30]
    logger.warning("[ScenarioRegistry] All retries failed, using fallback: %s", fallback_name)
    return fallback_name

def _levenshtein_similar(a: str, b: str, thr: float = 0.82) -> bool:
    """Check similarity of two strings using Levenshtein ratio.

    Args:
        a: First string.
        b: Second string.
        thr: Similarity threshold between 0 and 1. Defaults to 0.82.

    Returns:
        bool: True if similarity >= threshold, otherwise False.
    """
    similarity = SequenceMatcher(None, a, b).ratio()
    logger.debug("[ScenarioRegistry] Levenshtein similarity: %.3f between '%s' and '%s'", similarity, a, b)
    return similarity >= thr

def _llm_is_same(
    llm,
    a: str,
    b: str,
    thr: float = 0.82,
) -> Optional[bool]:
    """Determine if two scenario labels refer to the same scenario using LLM or fallback edit-distance.

    Args:
        llm: LLM object supporting `invoke(prompt)` method. If None, uses edit-distance fallback.
        a: First label string.
        b: Second label string.
        thr: Similarity threshold for fallback edit-distance comparison. Defaults to 0.82.

    Returns:
        Optional[bool]: True if same, False if different, None if uncertain, or LLM error.
    """
    if llm is None:
        fallback = _levenshtein_similar(a, b, thr)
        logger.warning("[ScenarioRegistry] No LLM provided for similarity, using fallback: %s", fallback)
        return fallback

    schema_parser = PydanticOutputParser(pydantic_object=SameScenarioOutput)

    prompt = PromptTemplate(
        template=SCENARIO_SIMILARITY_DETERMINE_PROMPT,
        input_variables=["label1", "label2"],
        partial_variables={"format_instructions": schema_parser.get_format_instructions()}
    )
    formated_prompt = prompt.format(label1=a, label2=b)

    logger.info("[ScenarioRegistry] Sending similarity prompt to LLM: %s", formated_prompt)

    raw_reply = llm.invoke(formated_prompt)
    logger.info("[ScenarioRegistry] Raw LLM similarity response: %s", raw_reply)

    try:

        parsed = schema_parser.parse(extract_content(raw_reply))

        if parsed.answer.upper().startswith("YES"):
            return True
        if parsed.answer.upper().startswith("NO"):
            return False

    except Exception as e:
        content = extract_content(raw_reply).upper()
        if "YES" in content:
            return True
        elif "NO" in content:
            return False
        logger.warning("[ScenarioRegistry] LLM similarity check failed: %s", e)

    return None

# ===================================================================
#                             CLASS: ScenarioRegistry
# ===================================================================
class ScenarioRegistry:
    """Registry for managing canonical scenario names and detecting duplicates or similar scenarios.

    This class generates canonical names for scenarios using an LLM (or fallback), stores them, and checks for duplicates.
    It supports registering listeners that will be called whenever a new scenario is added.

    Attributes:
        path (str): Path to the JSON file for storing scenarios.
        llm (object): LLM object used for name generation and similarity checks.
        llm_threshold (float): Threshold for LLM similarity check.
        edit_distance_threshold (float): Threshold for edit-distance fallback similarity check.
        data (Dict): Dictionary of stored scenarios.
        _listeners (List[Callable]): List of registered listener callbacks.
    """
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
        self,
        path: str = SCENARIO_REGISTRY_DEFAULT_CFG["scenario_file"],
        llm: Optional[object] = None,
        llm_threshold: float = 0.85,
        edit_distance_threshold: float = 0.82,
    ):
        """Initialize ScenarioRegistry and load scenarios from file.

        Args:
            path: Path to scenario JSON file.
            llm: Optional LLM object. Defaults to DeepSeekLLM() if None.
            llm_threshold: Similarity threshold for LLM-based matching.
            edit_distance_threshold: Similarity threshold for edit-distance fallback.
        """
        self.path = path
        self.llm = llm or DeepSeekLLM()
        self.llm_threshold = llm_threshold
        self.edit_distance_threshold = edit_distance_threshold
        self._listeners: List[Callable[[str], None]] = []
        self._load()

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def canonicalise(self, task_desc: str) -> str:
        """Canonicalize a user-provided task description into a scenario name.

        This function generates a normalized scenario name (using LLM or fallback), checks for duplicates
        or similar scenarios, and registers new ones if needed.

        Args:
            task_desc: User-provided scenario/task description.

        Returns:
            str: Canonical scenario name in snake_case.
        """
        descriptive_name = _generate_scenario_name_via_llm(self.llm, task_desc)

        if not descriptive_name:
            logger.warning("[ScenarioRegistry] No valid scenario name generated, using 'default'")
            return "default"

        if descriptive_name in self.data:
            logger.debug("[ScenarioRegistry] Scenario '%s' already exists.", descriptive_name)
            return descriptive_name

        for existing in self.data:
            same = _llm_is_same(self.llm, descriptive_name, existing, self.llm_threshold)
            if same is True:
                logger.info("[ScenarioRegistry] Reusing existing scenario: %s", existing)
                return existing
            if same is None and _levenshtein_similar(descriptive_name, existing, self.edit_distance_threshold):
                logger.info("[ScenarioRegistry] Fallback matched scenario via edit-distance: %s", existing)
                return existing

        self.data[descriptive_name] = {"desc": descriptive_name}
        self._save()
        logger.info("[ScenarioRegistry] New scenario added: %s", descriptive_name)

        for cb in self._listeners:
            try:
                cb(descriptive_name)
            except Exception as e:
                logger.warning("[ScenarioRegistry] Listener callback error: %s", e)

        return descriptive_name

    def register_listener(self, callback: Callable[[str], None]) -> None:
        """Register a callback to be invoked when a new scenario is added.

        Args:
            callback: A function accepting one argument (the scenario name).
        """
        self._listeners.append(callback)
        logger.debug("[ScenarioRegistry] Listener registered: %s", callback)

# ------------------------------------------------------------------ #
#                       Utility Methods / Static Helpers
# ------------------------------------------------------------------ #
    def _load(self) -> None:
        """Load existing scenarios from JSON file.

        If the file does not exist or fails to parse, initializes with default data.
        """
        if os.path.isfile(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self.data: Dict[str, Dict[str, str]] = json.load(f)
                logger.info("[ScenarioRegistry] Loaded scenarios from %s", self.path)
            except json.JSONDecodeError as e:
                logger.error("[ScenarioRegistry] JSON load failed: %s; resetting to default.", e)
                self.data = SCENARIO_REGISTRY_DEFAULT_CFG["default_data"].copy()
        else:
            self.data = SCENARIO_REGISTRY_DEFAULT_CFG["default_data"].copy()
            self._save()
            logger.info("[ScenarioRegistry] No existing file found, created new scenario file.")

        if "default" not in self.data:
            self.data.update(SCENARIO_REGISTRY_DEFAULT_CFG["default_data"])

    def _save(self) -> None:
        """Save current scenario data to JSON file.

        Handles potential exceptions during file writing.
        """
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
            logger.debug("[ScenarioRegistry] Saved scenarios to %s", self.path)
        except Exception as e:
            logger.error("[ScenarioRegistry] Save failed: %s", e)

# ===================================================================
#                             MAIN
# ===================================================================
