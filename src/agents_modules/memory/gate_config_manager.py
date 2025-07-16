# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
import os
from typing import Any, Dict, Optional
from pydantic import BaseModel

# ========== Third-Party Packages ==========
from langchain.output_parsers import PydanticOutputParser

# ========== Internal Application Modules ==========
from config import (
    MEMORY_GATE_DEFAULT_CFG
)

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
import logging
logger = logging.getLogger(__name__)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
class AutoSelectSchema(BaseModel):
    choose: Optional[str]
    new: Optional[str]
    cfg: Optional[Dict[str, Any]]

# ===================================================================
#                             CLASS: GateConfigManager
# ===================================================================
class GateConfigManager:
    """
    Lightweight profile manager for memory hyper‑parameters.
    """
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self, fpath: str = "memory_gate_config.json"):
        self.fpath = fpath
        self._data: Dict[str, Any] = {"profiles": {}, "active": None}
        self._load()
        self.default_cfg = MEMORY_GATE_DEFAULT_CFG
        logger.info("[GateConfigManager] Initialized with file: %s", fpath)

    # ------------------------------------------------------------------ #
    #                       Internal Methods
    # ------------------------------------------------------------------ #
    def _load(self):
        if os.path.isfile(self.fpath):
            with open(self.fpath, "r", encoding="utf-8") as f:
                self._data = json.load(f)
                logger.info("[GateConfigManager] Loaded config from %s", self.fpath)
        else:
            logger.warning("[GateConfigManager] Config file %s not found, using empty profiles.", self.fpath)
        self._data.setdefault("profiles", {"default": {}})
        self._data.setdefault("active", "default")
        logger.debug("[GateConfigManager] Loaded data: %s", self._data)

    # ------------------------------------------------------------------ #
    #                       IO
    # ------------------------------------------------------------------ #
    def get_active(self) -> Dict[str, Any]:
        profile = self._data["profiles"].get(self._data["active"], {})
        cfg = self.default_cfg.copy()
        cfg.update(profile)
        logger.info("[GateConfigManager] Retrieved active profile '%s': %s", self._data["active"], cfg)
        return cfg

    def switch(self, name: str):
        if name not in self._data["profiles"]:
            logger.error("[GateConfigManager] Profile '%s' not found. Available: %s", name, list(self._data["profiles"].keys()))
            raise KeyError(f"Profile '{name}' not found.")
        self._data["active"] = name
        self.save()
        logger.info("[GateConfigManager] Switched active profile to '%s'", name)

    def save(self):
        with open(self.fpath, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)
        logger.debug("[GateConfigManager] Saved config to %s", self.fpath)

    def select_or_create_by_scenario(
            self,
            scenario_name: str,
    ):
        if scenario_name in self._data["profiles"]:
            self.switch(scenario_name)
            logger.info("[GateConfigManager] Selected existing profile for scenario: %s", scenario_name)
        else:
            cfg_to_use = self.default_cfg.copy() if self.default_cfg else MEMORY_GATE_DEFAULT_CFG.copy()
            self.add_profile(scenario_name, cfg_to_use)
            logger.info("[GateConfigManager] Created new profile for scenario: %s with default config.", scenario_name)

    # ------------------------------------------------------------------ #
    #                       Add or update profile / param
    # ------------------------------------------------------------------ #
    def add_profile(self,
                    name: str,
                    cfg: Dict[str, Any]
                    ):
        self._data["profiles"][name] = cfg
        self._data["active"] = name
        self.save()
        logger.info("[GateConfigManager] Added new profile '%s' with config: %s", name, cfg)

    def update_param(self,
                     key: str,
                     value: Any,
                     profile: Optional[str] = None
                     ):
        prof = profile or self._data["active"]
        self._data["profiles"].setdefault(prof, {})[key] = value
        self.save()
        logger.info("[GateConfigManager] Updated param '%s' in profile '%s' to: %s", key, prof, value)

    # ------------------------------------------------------------------ #
    #                       Auto-selection via LLM
    # ------------------------------------------------------------------ #
    @staticmethod
    def _call_llm(llm, prompt: str, parser=None):
        if hasattr(llm, "invoke"):
            from langchain.schema import HumanMessage
            response = llm.invoke([HumanMessage(content=prompt)])
            return parser.parse(response.content) if parser else response.content
        elif hasattr(llm, "predict"):
            result = llm.predict(prompt)
            return parser.parse(result) if parser else result
        else:
            logger.error("[GateConfigManager] LLM object does not support known interface (predict or invoke).")
            raise ValueError("LLM object does not support known interface (predict or invoke).")

    def auto_select(self,
                    llm,
                    context_desc: str
                    ):
        parser = PydanticOutputParser(pydantic_object=AutoSelectSchema)
        format_instructions = parser.get_format_instructions()

        choices = "\n".join(self._data["profiles"].keys())
        prompt = (
            "You are an autonomous agent that can adjust its memory parameters.\n"
            f"Existing profiles:\n{choices}\n"
            "Based on the following scenario, choose the best profile name "
            "or propose a new profile with modified parameters.\n"
            f"{format_instructions}\n\n"
            f"Scenario:\n{context_desc}"
        )
        logger.debug("[GateConfigManager] Auto-select prompt:\n%s", prompt)

        try:
            parsed = self._call_llm(llm, prompt, parser=parser)
            logger.info("[GateConfigManager] Auto-select LLM decision: %s", parsed)

            if parsed.choose and parsed.choose in self._data["profiles"]:
                self.switch(parsed.choose)
                logger.info("[GateConfigManager] Auto-selected existing profile: %s", parsed.choose)
            elif parsed.new and parsed.cfg:
                self.add_profile(parsed.new, parsed.cfg)
                logger.info("[GateConfigManager] Auto-created new profile: %s", parsed.new)
            else:
                logger.warning("[GateConfigManager] LLM decision format not recognized. Fallback to current active profile.")

        except Exception as e:
            logger.exception("[GateConfigManager] LLM auto_select failed: %s", e)