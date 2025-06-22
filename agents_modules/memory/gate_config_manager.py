# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
import os
import logging
from typing import Any, Dict, Optional

# ========== Internal Application Modules ==========
from .constants import (LOG_DIR,
                        MEMORY_GATE_DEFAULT_CFG)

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
#                             CLASS: GateConfigManager
# ===================================================================
class GateConfigManager:
    """
    Lightweight profile manager for memory hyper‑parameters.
    """
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self, fpath: str = "memory_config.json"):
        self.fpath = fpath
        self._data: Dict[str, Any] = {"profiles": {}, "active": None}
        self._load()

    # ------------------------------------------------------------------ #
    #                       Internal Methods
    # ------------------------------------------------------------------ #
    def _load(self):
        if os.path.isfile(self.fpath):
            with open(self.fpath, "r", encoding="utf-8") as f:
                self._data = json.load(f)
                logger.info(f"Loaded config from {self.fpath}")
        else:
            logger.warning(f"Config file {self.fpath} not found, initializing empty config.")
        self._data.setdefault("profiles", {"default": {}})
        self._data.setdefault("active", "default")
        logger.debug(f"Initial config: {self._data}")

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #

    # ---------- IO ----------
    def get_active(self) -> Dict[str, Any]:
        profile = self._data["profiles"].get(self._data["active"], {})
        cfg = MEMORY_GATE_DEFAULT_CFG.copy()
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

    # ---------- Add or update profile / param ----------
    def add_profile(self,
                    name: str,
                    cfg: Dict[str, Any]
                    ):
        self._data["profiles"][name] = cfg
        self._data["active"] = name
        self.save()
        logger.info(f"Added new profile '{name}' with config: {cfg}")

    def update_param(self,
                     key: str,
                     value: Any,
                     profile: Optional[str] = None
                     ):
        prof = profile or self._data["active"]
        self._data["profiles"].setdefault(prof, {})[key] = value
        self.save()
        logger.info(f"Updated param '{key}' in profile '{prof}' to: {value}")

    # ---------- Auto-selection via LLM ----------
    def auto_select(self,
                    llm,
                    context_desc: str
                    ):
        """
        Use the agent's LLM to choose or create a config profile
        given a textual description of the current scenario.
        """
        choices = "\n".join(self._data["profiles"].keys())
        prompt = (
            "You are an autonomous agent that can adjust its memory parameters.\n"
            f"Existing profiles:\n{choices}\n"
            "Based on the following scenario, choose the best profile name "
            "or propose a new profile with modified parameters "
            "(output JSON: {\"choose\":\"name\"} or {\"new\":\"name\", \"cfg\":{...}}):\n"
            f"{context_desc}"
        )
        logger.debug(f"Auto-select prompt:\n{prompt}")

        try:
            decision = json.loads(llm.predict(prompt))
            logger.info(f"Auto-select LLM decision: {decision}")
        except Exception as e:
            logger.error(f"LLM auto_select failed: {e}")
            return  # fail-safe

        if isinstance(decision, dict):
            if ("choose" in decision
                    and decision["choose"] in self._data["profiles"]):
                self.switch(decision["choose"])
            elif ("new" in decision
                  and "cfg" in decision):
                self.add_profile(decision["new"], decision["cfg"])
            else:
                logger.warning("LLM decision format not recognized.")
        else:
            logger.warning("LLM decision is not a dict.")
