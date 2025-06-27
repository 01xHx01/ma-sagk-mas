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
from typing import Any, Dict, List, Optional, Sequence, Iterator

# ========== Third-Party Packages ==========
from langchain.memory import (
    ConversationBufferWindowMemory,
)
from langchain.schema import SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.runnables.config import RunnableConfig
from langchain_community.chat_message_histories import RedisChatMessageHistory

# ========== Internal Application Modules ==========
from .constants import (LOG_DIR,
                        WORKING_MEMORY_DEFAULT_CFG,
                        REDIS_URL)
from .short_term_memory import ShortTermMemory
from .event_record import EventRecord
from agents_modules.profiling import Profile, PromptBuilder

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
#                             CLASS: WorkingMemory
# ===================================================================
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
                 cfg: Optional[Dict[str, Any]] = None,
                 stm: ShortTermMemory = None,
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
    def add_dialogue(self,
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

        event = EventRecord(
                task_id=self.task_id,
                agent_id=self.agent_id,
                type="dialogue",
                content=f"[{role}] {content}",
                context="chat",
                meta={"source": "wm_add"},
            )
        self.stm.add(event)

        logger.info(f"[WorkingMemory Add] Role: {role}, Content: {content}")

    def add_perception_dialogue(
            self,
            perception_event: Dict[str, Any],
    ):
        """Write perceived events into dialogue and automatically map roles"""
        top_keys = list(perception_event.keys())
        if not top_keys:
            logger.warning("[WorkingMemory AddPerceptionDialogue] Empty event received.")
            return
        category = top_keys[0]
        content_dict = perception_event[category]
        content = json.dumps(content_dict, ensure_ascii=False)

        msg_cls = self.cfg["ROLE_MAP"].get(category, SystemMessage)
        msg = msg_cls(content=content)
        self.history.add_message(msg)

        event = EventRecord(
            task_id=self.task_id,
            agent_id=self.agent_id,
            type="dialogue",
            content=f"[{category}] {content}",
            context="perception",
            meta={"source": "agent_perception"}
        )
        self.stm.add(event)

        logger.info(f"[WorkingMemory AddPerceptionDialogue] Category: {category}, Content: {content}")

    def add_scratchpad(self, content: str) -> None:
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

    def add_profile(self,profile: Profile):
        label = "profile"
        prompt = PromptBuilder.build_system_prompt(profile)
        msg = SystemMessage(content=prompt)
        self.history.add_message(msg)
        event = EventRecord(
            task_id=self.task_id,
            agent_id=self.agent_id,
            type="scratchpad_profiling",
            content=f"[scratchpad] {prompt}",
            meta={"source": f"{label}_system_event"}
        )
        self.stm.add(event)

        logger.info(f"[WorkingMemory Add Agent Profile] Label: {label}, Content: {prompt}")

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

    def snapshot(self) -> List[EventRecord]:
        records: List[EventRecord] = []
        for m in self.history.messages:
            event = EventRecord(
                task_id=self.task_id,
                agent_id=self.agent_id,
                type="wm_snapshot",
                content=m.content,
                meta={"origin_type": m.type}
            )
            records.append(event)
        return records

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

# ===================================================================
#                             CLASS: WorkingMemoryNode
# ===================================================================
class WorkingMemoryNode(Runnable[Dict[str, Any], Dict[str, Any]]):
    def __init__(self, wm):
        self.wm = wm

    def invoke(
        self,
        input: Dict[str, Any],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any
    ) -> Dict[str, Any]:
        user_input = input.get("input", "").strip()
        if user_input:
            self.wm.conv_memory.chat_memory.add_user_message(user_input)

        history_prompt = self.wm.conv_memory.load_memory_variables({}).get("history", "")

        return {
            **input,
            "memory": self.wm,
            "history_prompt": history_prompt,
        }

    def batch(
        self,
        inputs: Sequence[Dict[str, Any]],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any
    ) -> Sequence[Dict[str, Any]]:
        return [self.invoke(i, config=config, **kwargs) for i in inputs]

    def stream(
        self,
        input: Dict[str, Any],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any
    ) -> Iterator[Dict[str, Any]]:
        yield self.invoke(input, config=config, **kwargs)