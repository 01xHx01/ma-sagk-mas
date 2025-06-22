"""
@File        : working_memory.py
@Author      : 10045
@Date        : 2025/6/17
@Description : Brief description of this module's purpose.
"""
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import json, time
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

# ========== Third-Party Packages ==========
from langchain.memory import (
    ConversationBufferWindowMemory,
)
from langchain.schema import AIMessage, HumanMessage, SystemMessage
from langchain_community.chat_message_histories import RedisChatMessageHistory

# ========== Internal Application Modules ==========
from .constants import (LOG_DIR,
                        WORKING_MEMORY_DEFAULT_CFG,
                        REDIS_URL)
from .short_term_memory import ShortTermMemory
from .memory_item import EventRecord

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
__all__ = ["WorkingMemory"]

os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "working_memory.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
# ===================================================================
#                             UTILS
# ===================================================================

# ========== Global Variable ==========
class WorkingMemory:
    """
    Only assumes the responsibility of "working memory/scratch-pad":
    - k window conversation cache (ConversationBufferWindowMemory)
    - RedisChatMessageHistory for lightweight persistence (TTL can be set)
    - Does not write to the vector library, is not directly coupled with LTM/STM, but supports writing to STM
    """
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self,
                 agent_id: str,
                 session_id: str,
                 stm: ShortTermMemory,
                 cfg: Optional[Dict[str, Any]] = None
                 ):
        cfg = cfg or WORKING_MEMORY_DEFAULT_CFG
        self.cfg = cfg
        self.agent_id = agent_id or "agent_default"
        self.session_id = f"wm-{session_id}"
        self.task_id = session_id

        self.history = RedisChatMessageHistory(session_id=self.session_id,
                                               url=REDIS_URL)

        ttl = self.cfg["wm_ttl"]
        if ttl:
            self.history.redis_client.expire(self.history.key, ttl)
        self.conv_memory = ConversationBufferWindowMemory(
            k=self.cfg["max_wm"],
            memory_key="history",
            chat_memory=self.history,
            return_messages=True,
        )

        self.stm = stm

        logger.info(f"[WorkingMemory Init] Agent: {self.agent_id}, Session: {self.session_id}, TTL: {ttl}")

    # ------------------------------------------------------------------ #
    #                       Public API
    # ------------------------------------------------------------------ #

    # ---------- IO ----------
    def add(self,
            role: str,
            content: str):
        """Add a user or assistant message to both short- and long-term memory."""
        role = role.lower()
        cls = self.cfg["ROLE_MAP"].get(role)
        if not cls:
            logger.error(f"[WorkingMemory Add] Unknown role: {role}")
            raise ValueError(f"Unknown role: {role}")
        msg_obj = cls(content)
        self.history.add_message(msg_obj)

        record = EventRecord(
                task_id=self.task_id,
                agent_id=self.agent_id,
                type="dialogue",
                content=f"[{role}] {content}",
                context="chat",
                meta={"source": "wm_add"},
            )
        self.stm.add(record)

        logger.info(f"[WorkingMemory Add] Role: {role}, Content: {content}")

    def append_scratchpad(self, content: str) -> None:
        """Append scratchpad to WM + STM"""
        msg_obj = SystemMessage(content=f"[scratchpad] {content}")
        self.history.add_message(msg_obj)

        # ~~~~~~ Synchronous STM ~~~~~~
        event = EventRecord(
            task_id=self.task_id,
            agent_id=self.agent_id,
            type="scratchpad",
            content=f"[scratchpad] {content}",
            meta={"source": "wm_scratchpad"}
        )
        self.stm.add(event)

        logger.info(f"[WorkingMemory AppendScratchpad] Content: {content}")

    def get_scratchpad(self) -> List[str]:
        """Return scratchpad as an ordered list of message strings."""
        scratchpad = [
            m.content for m in self.history.messages
            if m.type == "system" and m.content.startswith("[scratchpad]")
        ]
        logger.info(f"[WorkingMemory GetScratchpad] Count: {len(scratchpad)}")
        return scratchpad

    def get_history(self) -> str:
        """Return a short-term chat window as a single formatted string."""
        history = self.conv_memory.load_memory_variables({}).get("history", "")
        logger.info(f"[WorkingMemory GetHistory] Length: {len(history)} chars")
        return history

    def clear(self) -> None:
        """Clear conversation buffer"""
        self.conv_memory.clear()
        self.history.clear()
        logger.info(f"[WorkingMemory Clear] Cleared session: {self.session_id}")

    # ---------- Compatible with LangChain ----------
    def save_context(self,
                     inputs: Dict[str, Any],
                     outputs: Dict[str, str]):
        self.conv_memory.save_context(inputs, outputs)

        # ~~~~~~ Synchronous STM ~~~~~~
        dumped_inputs = json.dumps(inputs, ensure_ascii=False)
        dumped_outputs = json.dumps(outputs, ensure_ascii=False)
        text = f"[WM save_context]\nInput: {dumped_inputs}\nOutput: {dumped_outputs}"
        event = EventRecord(
            task_id=self.task_id,
            agent_id=self.agent_id,
            type="wm_save_context",
            content=text,
            meta={"source": "wm_save_context"}
        )
        self.stm.add(event)
        logger.info(f"[WorkingMemory SaveContext] Inputs: {inputs}, Outputs: {outputs}")

    def load_memory_variables(self,
                              inputs: Dict[str, Any]
                              ) -> Dict[str, Any]:
        memory_vars = self.conv_memory.load_memory_variables(inputs)
        logger.info(f"[WorkingMemory LoadMemoryVariables] Inputs: {inputs}, MemoryVars: {memory_vars}")
        return memory_vars

    # ---------- Debugging / Persistence ----------
    def dump_to_file(self):
        data = [m.model_dump() for m in self.history.messages]
        path = Path(f"{self.cfg['wm_checkpoints']}/{self.session_id}_backup.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        logger.info(f"[WorkingMemory DumpToFile] Dumped {len(data)} messages to {path}")

    def restore_from_file(self):
        self.clear()
        path = Path(f"{self.cfg.get('wm_checkpoints')}/{self.session_id}_backup.json")
        if not path.exists():
            logger.warning(f"[WorkingMemory RestoreFromFile] Backup file not found: {path}")
            return
        msgs = json.loads(path.read_text())
        for m in msgs:
            role_cls = self.cfg["ROLE_MAP"].get(m["type"])
            if role_cls:
                self.history.add_message(role_cls(m.get("content") or m["data"]["content"]))
        logger.info(f"[WorkingMemory RestoreFromFile] Restored {len(msgs)} messages from {path}")