import json
import os
from typing import Any, Dict, List

# ========== Procedural Memory (json) ==========
class ProceduralMemory:
    """
    Very lightweight store for tool / program calls (procedural knowledge).
    """

    def __init__(self, json_path: str):
        self.json_path = json_path
        self.records: List[Dict[str, Any]] = []
        self._load()

    # ------------------------------------------------------------------ #
    #                       core ops
    # ------------------------------------------------------------------ #
    def add(self, record: Dict[str, Any]) -> None:
        """
        record should at minimum contain:
            { "tool": str, "args": {...}, "ts": float, "result": Any }
        """
        self.records.append(record)

    def query(self, keyword: str, k: int = 5) -> List[Dict[str, Any]]:
        keyword_lower = keyword.lower()
        hits = [
            r for r in self.records
            if keyword_lower in json.dumps(r, ensure_ascii=False).lower()
        ]
        return hits[:k]

    # ------------------------------------------------------------------ #
    #                       persistence
    # ------------------------------------------------------------------ #
    def save(self) -> None:
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)

    def _load(self) -> None:
        if os.path.isfile(self.json_path):
            with open(self.json_path, "r", encoding="utf-8") as f:
                self.records = json.load(f)
