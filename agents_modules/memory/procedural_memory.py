# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import json
import os
import logging
from typing import Any, Dict, List

# ========== Internal Application Modules ==========
from .event_record import EventRecord
from .constants import PROCEDURE_MEMORY_DEFAULT_CFG, LOG_DIR

# ===================================================================
#                             Environment & default constants
# ===================================================================
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOG_DIR, "procedural_memory.log"),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: ProceduralMemory
# ===================================================================
class ProceduralMemory:
    """
    Very lightweight store for tool / program calls (procedural knowledge).
    """

    def __init__(self,
                 json_path: str=PROCEDURE_MEMORY_DEFAULT_CFG["procedure_db"],
                 ):
        # ------------------------------------------------------------------ #
        #                       Constructor
        # ------------------------------------------------------------------ #
        self.json_path = json_path
        self.records: List[Dict[str, Any]] = []
        self._load()
        logger.info("ProceduralMemory initialized. Loaded %d records from %s",
                    len(self.records),
                    self.json_path)

    def _load(self) -> None:
        if os.path.isfile(self.json_path):
            with open(self.json_path, "r", encoding="utf-8") as f:
                self.records = json.load(f)
            logger.info("_load: loaded %d records from %s", len(self.records), self.json_path)
        else:
            self.records = []
            logger.info("_load: no existing file at %s, starting empty", self.json_path)

    # ------------------------------------------------------------------ #
    #                       IO
    # ------------------------------------------------------------------ #
    def add(self,
            event: EventRecord
            ) -> None:
        """
        record should at minimum contain:
            { "tool": str, "args": {...}, "ts": float, "result": Any }
        """
        record = {
            "tool": event.tool or "",
            "args": event.args or {},
            "result": event.result or "",
            "ts": event.ts,
        }
        hits = self.query(record["tool"], k=PROCEDURE_MEMORY_DEFAULT_CFG["QUERY_DEFAULT_TOP_K"])
        for r in hits:
            if (r["tool"] == record["tool"] and
                    r["args"] == record["args"] and
                    r["result"] == record["result"]):
                # already exists
                logger.info("add: duplicate tool call skipped: tool='%s'",
                            record["tool"])
                return

        self.records.append(record)
        self.save()
        logger.info("add: new tool call added: tool='%s'",
                    record["tool"])

    def query(self, keyword: str,
              k: int = PROCEDURE_MEMORY_DEFAULT_CFG["QUERY_DEFAULT_TOP_K"]
              ) -> List[Dict[str, Any]]:
        keyword_lower = keyword.lower()
        hits = [
            r for r in self.records
            if keyword_lower in json.dumps(r, ensure_ascii=False).lower()
        ]
        logger.info("query: keyword='%s', hits=%d",
                    keyword, len(hits))
        return hits[:k]

    # ------------------------------------------------------------------ #
    #                       persistence
    # ------------------------------------------------------------------ #
    def save(self) -> None:
        os.makedirs(os.path.dirname(self.json_path), exist_ok=True)
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)
        logger.info("save: %d records saved to %s",
                    len(self.records),
                    self.json_path)
