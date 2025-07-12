"""
@File: working_memory.py
@Author: 10045
@Date: 2025/6/17
@Description : Brief description of this module's purpose.
"""
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Iterator

# ========== Third-Party Packages ==========
from langchain.schema import SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.runnables.config import RunnableConfig
from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.memory import ConversationSummaryBufferMemory

# ========== Internal Application Modules ==========
from .memory_item import MemoryItem
from src.agents_modules.profiling import Profile
from config import ENV, LOG_DIR, WORKING_MEMORY_DEFAULT_CFG

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
__all__ = ["WorkingMemory"]

logger = logging.getLogger(__name__)

REDIS_URL = ENV["REDIS_URL"]
# ===================================================================
#                             CLASS: WorkingMemory
# ===================================================================
class WorkingMemory:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self,
                 agent_id: str,
                 session_id: str,
                 wm_cfg: Optional[Dict[str, Any]] = None,
                 llm = None,
                 ):
        self.cfg = wm_cfg or WORKING_MEMORY_DEFAULT_CFG
        self.agent_id = agent_id or "agent_default"
        self.session_id = f"wm-{session_id}"
        self.task_id = session_id

        self.history = RedisChatMessageHistory(session_id=self.session_id,
                                               url=REDIS_URL)

        ttl = self.cfg["wm_ttl"]
        if ttl:
            self.history.redis_client.expire(self.history.key, ttl)
        self.conv_memory = ConversationSummaryBufferMemory(
            llm = llm,
            max_token_limit=self.cfg.get("max_token_limit", 1500),
            memory_key="history",
            chat_memory=self.history,
            return_messages=True,
        )

        logger.info(f"[WorkingMemory Init] Agent: {self.agent_id}, Session: {self.session_id}, TTL: {ttl}")

        self.runnable_history_node = RunnableWithMessageHistory(
            runnable=WorkingMemoryNode(self),
            get_session_history=lambda session_id: self.history,
            history_messages_key="messages"
        )

    # ------------------------------------------------------------------ #
    #                       IO
    # ------------------------------------------------------------------ #
    def add_dialogue(
            self,
            role: str,
            content: str,
            tags: Optional[List[str]] = None,
            category: Optional[str] = None,
            priority: Optional[str] = None,
    ):
        """Add a user or assistant message to both short- and long-term memory."""
        role = role.lower()
        cls = self.cfg["ROLE_MAP"].get(role)
        if not cls:
            logger.error(f"[WorkingMemory Add] Unknown role: {role}")
            raise ValueError(f"Unknown role: {role}")

        metadata = {
            "tags": tags or [],
            "category": category or "general",
            "priority": priority or "medium"
        }
        meta_str = json.dumps(metadata, ensure_ascii=False)
        content_with_meta = f"{content}\n[meta]{meta_str}"

        msg_obj = cls(content=f"[dialogue] {content_with_meta}")
        self.history.add_message(msg_obj)

        logger.info(f"[WorkingMemory Add] "
                    f"Role: {role}, "
                    f"Content: {content}, "
                    f"Tags: {tags}, "
                    f"Category: {category}, "
                    f"Priority: {priority}")

    def add_perception_dialogue(
            self,
            perception_event: MemoryItem,
    ):
        """Write perceived events into dialogue and automatically map roles"""
        if not perception_event:
            logger.warning("[WorkingMemory AddPerceptionDialogue] Empty perception event received.")
            return
        content_preview = perception_event.to_summary_line()
        msg_cls = self.cfg["ROLE_MAP"].get(perception_event.source, SystemMessage)
        msg = msg_cls(content=f"[perception] {content_preview}")

        self.history.add_message(msg)

        logger.info(f"[WorkingMemory AddPerceptionDialogue] "
                    f"Category: {perception_event.type}, "
                    f"Content: {content_preview}")

    def add_scratchpad(self, content: str) -> None:
        """Append scratchpad to WM"""
        msg_obj = SystemMessage(content=f"[scratchpad] {content}")
        self.history.add_message(msg_obj)

        logger.info(f"[WorkingMemory AppendScratchpad] Content: {content}")

    def add_profile(self,profile: Profile):
        label = "profile"
        prompt = profile.build_system_prompt()
        msg = SystemMessage(content=f"[profile] {prompt}")
        self.history.add_message(msg)

        logger.info(f"[WorkingMemory Add Agent Profile] Label: {label}, Content: {prompt}")

    def query_messages_by_tag(self, tag: str) -> List[str]:
        """Query messages containing a specific tag."""
        results = []
        for m in self.history.messages:
            if "[meta]" in m.content:
                try:
                    meta_part = m.content.split("[meta]", 1)[-1]
                    meta = json.loads(meta_part)
                    if tag in meta.get("tags", []):
                        results.append(m.content)
                except json.JSONDecodeError:
                    continue
        logger.info(f"[WorkingMemory Query] Found {len(results)} messages with tag: {tag}")
        return results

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

    def snapshot(self) -> List[MemoryItem]:
        records: List[MemoryItem] = []
        for m in self.history.messages:
            item = MemoryItem(
                task_id=self.task_id,
                agent_id=self.agent_id,
                type="wm_snapshot",
                content=m.content,
                meta={"origin_type": m.type}
            ) # type: ignore
            records.append(item)
        return records

    def clear(self) -> None:
        """Clear conversation buffer"""
        self.conv_memory.clear()
        self.history.clear()
        logger.info(f"[WorkingMemory Clear] Cleared session: {self.session_id}")

    # ------------------------------------------------------------------ #
    #                       Debugging / Persistence
    # ------------------------------------------------------------------ #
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
class WorkingMemoryNode(
    Runnable[Dict[str, Any],
    Dict[str, Any]]
):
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
