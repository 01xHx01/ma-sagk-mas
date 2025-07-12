# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
import os
import logging
from typing import Any, Dict, Optional
from pydantic import BaseModel

# ========== Third-Party Packages ==========
from langchain.output_parsers import PydanticOutputParser

# ========== Internal Application Modules ==========
from config import (
    LOG_DIR,
    MEMORY_GATE_DEFAULT_CFG
)

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "memory_config_manager.log")),
        logging.StreamHandler()
    ]
)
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

    # ------------------------------------------------------------------ #
    #                       Internal Methods
    # ------------------------------------------------------------------ #
    def _load(self):
        if os.path.isfile(self.fpath):
            with open(self.fpath, "r", encoding="utf-8") as f:
                self._data = json.load(f)
                logger.info(f"Loaded meta_strategy from {self.fpath}")
        else:
            logger.warning(f"Config file {self.fpath} not found, initializing empty meta_strategy.")
        self._data.setdefault("profiles", {"default": {}})
        self._data.setdefault("active", "default")
        logger.debug(f"Initial meta_strategy: {self._data}")

    # ------------------------------------------------------------------ #
    #                       IO
    # ------------------------------------------------------------------ #
    def get_active(self) -> Dict[str, Any]:
        profile = self._data["profiles"].get(self._data["active"], {})
        cfg = self.default_cfg.copy()
        cfg.update(profile)
        logger.info(f"Get active profile '{self._data['active']}': {cfg}")
        return cfg

    def switch(self, name: str):
        if name not in self._data["profiles"]:
            logger.error(f"Profile '{name}' not found in profiles.")
            raise KeyError(f"Profile '{name}' not found.")
        self._data["active"] = name
        self.save()
        logger.info(f"Switched active profile to '{name}'.")

    def save(self):
        with open(self.fpath, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)
        logger.info(f"Config saved to {self.fpath}.")

    def select_or_create_by_scenario(
            self,
            scenario_name: str,
    ):
        """
        Select an existing profile by scenario name, or create a new one if not found.

        Args:
            scenario_name: Scenario name returned from infer_context_node.
        """
        if scenario_name in self._data["profiles"]:
            self.switch(scenario_name)
            logger.info(f"Switched to existing profile for scenario: {scenario_name}")
        else:
            cfg_to_use = self.default_cfg.copy() if self.default_cfg else MEMORY_GATE_DEFAULT_CFG.copy()
            self.add_profile(scenario_name, cfg_to_use)
            logger.info(f"Created new profile for scenario: {scenario_name} with default config.")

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
        logger.info(f"Added new profile '{name}' with meta_strategy: {cfg}")

    def update_param(self,
                     key: str,
                     value: Any,
                     profile: Optional[str] = None
                     ):
        prof = profile or self._data["active"]
        self._data["profiles"].setdefault(prof, {})[key] = value
        self.save()
        logger.info(f"Updated param '{key}' in profile '{prof}' to: {value}")

    # ------------------------------------------------------------------ #
    #                       Auto-selection via LLM
    # ------------------------------------------------------------------ #
    @staticmethod
    def _call_llm(llm, prompt: str, parser=None):
        if hasattr(llm, "invoke"):
            from langchain.schema import HumanMessage
            response = llm.invoke([HumanMessage(content=prompt)])
            if parser:
                return parser.parse(response.content)
            return response.content
        elif hasattr(llm, "predict"):
            result = llm.predict(prompt)
            if parser:
                return parser.parse(result)
            return result
        else:
            raise ValueError("LLM object does not support known interface (predict or invoke).")

    def auto_select(self,
                    llm,
                    context_desc: str
                    ):
        """
        Use the agent's LLM to choose or create a meta_strategy profile
        given a textual description of the current scenario.
        """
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
        logger.debug(f"Auto-select prompt:\n{prompt}")

        try:
            parsed = self._call_llm(llm, prompt, parser=parser)
            logger.info(f"Auto-select LLM decision: {parsed}")
            if parsed.choose and parsed.choose in self._data["profiles"]:
                self.switch(parsed.choose)
            elif parsed.new and parsed.cfg:
                self.add_profile(parsed.new, parsed.cfg)
            else:
                logger.warning("LLM decision format not recognized.")

        except Exception as e:
            logger.error(f"LLM auto_select failed: {e}")
            return  # fail-safe
