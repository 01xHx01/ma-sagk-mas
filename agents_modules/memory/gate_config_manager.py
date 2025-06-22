# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
import os
from typing import Any, Dict, Optional

# ========== Internal Application Modules ==========
from .constants import DEFAULT_CFG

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
        self._data.setdefault("profiles", {"default": {}})
        self._data.setdefault("active", "default")

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #

    # ---------- IO ----------
    def get_active(self) -> Dict[str, Any]:
        profile = self._data["profiles"].get(self._data["active"], {})
        cfg = DEFAULT_CFG.copy()
        cfg.update(profile)
        return cfg

    def switch(self, name: str):
        if name not in self._data["profiles"]:
            raise KeyError(f"Profile '{name}' not found.")
        self._data["active"] = name
        self.save()

    def save(self):
        with open(self.fpath, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2)

    # ---------- Add or update profile / param ----------
    def add_profile(self,
                    name: str,
                    cfg: Dict[str, Any]
                    ):
        self._data["profiles"][name] = cfg
        self._data["active"] = name
        self.save()

    def update_param(self,
                     key: str,
                     value: Any,
                     profile: Optional[str] = None
                     ):
        prof = profile or self._data["active"]
        self._data["profiles"].setdefault(prof, {})[key] = value
        self.save()

    # ---------- Auto-selection via LLM ----------
    def auto_select(self,
                    llm,
                    context_desc: str
                    ):
        """
        Use the agent's LLM to choose or create a config profile
        given a textual description of current scenario.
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
        try:
            decision = json.loads(llm.predict(prompt))
        except Exception:
            return  # fail-safe

        if isinstance(decision, dict):
            if ("choose" in decision
                    and decision["choose"] in self._data["profiles"]):
                self.switch(decision["choose"])
            elif ("new" in decision
                  and "cfg" in decision):
                self.add_profile(decision["new"], decision["cfg"])
