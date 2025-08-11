# ===================================================================
#                             IMPORTS
# ===================================================================
from __future__ import annotations

# ========== Standard Library ==========
import asyncio
import logging
import json
import threading
import tkinter as tk
import uuid

logger = logging.getLogger(__name__)
# ========== Third-Party Packages ==========
import instructor
from typing import Any, Dict, Optional, Union
from pydantic import BaseModel
from openai import OpenAI

# ========== Internal Application Modules ==========
from src.schemas.memory_item import MemoryItem, MsgRole
from config import ENV, AGENT_MSG_PROMPT, PERCEPTION__DEFAULT_CFG

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
class _MemorySchema(BaseModel):
    msg_role: Optional[MsgRole] = None
    agent_id: Optional[str] = None
    task_id: Optional[str] = None
    type: Optional[str] = None
    content: Optional[str] = None
    context: Optional[str] = None
    tool: Optional[str] = None
    args: Union[Dict[str, Any], str, None] = None
    result: Optional[str] = None
    source: Optional[str] = None
    status: Optional[str] = None
    entity: Optional[str] = None

# ========== Perception Module Class ==========
class PerceptionModule:
    def __init__(
            self,
            name: str = "perception",
            model_name: Optional[str] = None,
            temperature: Optional[float] = None,
            *,
            launch_gui: bool = False,
            agent=None,
            input_queue=None,
            main_loop=None,
            perception_adapter=None,
    ):
        self.name = name
        self.model_name = model_name or PERCEPTION__DEFAULT_CFG["model_name"]
        self.temperature = temperature or PERCEPTION__DEFAULT_CFG["temperature"]
        self.agent = agent
        self.input_queue = input_queue
        self.loop = main_loop
        self._review_waiters: Dict[str, asyncio.Future] = {}
        self._review_queue: asyncio.Queue = asyncio.Queue()

        # OpenAI + Instructor client
        self._client = instructor.from_openai(OpenAI(api_key=ENV["OPENAI_API_KEY"]))

        # GUI
        self._gui_launched = False
        if launch_gui:
            self.launch_gui()

        self.adapter = perception_adapter

    # ------------------------------------------------------------------ #
    #                       Perception Adapter
    # ------------------------------------------------------------------ #
    def get_snapshot_state(self) -> dict:
        if self.adapter:
            return self.adapter.get_state_snapshot()
        return {}

    def get_bottle_positions(self) -> dict:
        if self.adapter:
            return self.adapter.get_bottle_states()
        return {}

    # ------------------------------------------------------------------ #
    #                       Internal Helpers
    # ------------------------------------------------------------------ #

    def _parse_generic_auto(
            self,
            text: str,
            meta: Dict[str, Any]
    ) -> MemoryItem:
        logger.info("[PerceptionModule._parse_generic_auto] Parsing text via LLM.")

        try:
            prompt = f"{AGENT_MSG_PROMPT}Text:\n{text}"

            result = self._client.chat.completions.create(
                response_model=_MemorySchema,
                messages=[{"role": "user", "content": prompt}],
                model=self.model_name,
                temperature=self.temperature,
                max_retries=6,
            )

            data = result.model_dump()
            mem_fields = set(_MemorySchema.model_fields.keys())
            item_data = {k: v for k, v in data.items() if k in mem_fields}
            extracted_meta = {k: v for k, v in data.items() if k not in mem_fields}

            if isinstance(item_data.get("args"), str):
                try:
                    item_data["args"] = json.loads(item_data["args"])
                except json.JSONDecodeError:
                    item_data["args"] = {}

            item_data["content"] = item_data.get("content") or text

            if "msg_role" in item_data and item_data["msg_role"]:
                item_data["msg_role"] = MsgRole(item_data["msg_role"])
            else:
                item_data["msg_role"] = MsgRole.TASK

            meta.update(extracted_meta)
            item_data["agent_id"] = item_data.get("agent_id") or "perception"
            if not item_data.get("task_id"):
                item_data["task_id"] = str(uuid.uuid4())
            item_data["type"] = item_data.get("type") or "free_text"
            item_data["source"] = item_data.get("source") or "human"
            item_data["args"] = item_data.get("args") or {}
            item_data["meta"] = meta

            logger.info("[PerceptionModule._parse_generic_auto] Parsing succeeded.")
            return MemoryItem(**item_data)

        except Exception as exc:
            logger.error(f"[PerceptionModule._parse_generic_auto] Parsing failed, fallback to summary: {exc}")
            summary = text if len(text) < 80 else text[:77] + "..."
            meta.setdefault("summary", summary)

            return MemoryItem(
                msg_role=MsgRole.TASK,
                agent_id="perception",
                task_id=meta.pop("task_id", "task_unknown"),
                type="free_text",
                content=summary,
                source=meta.get("source", "human"),
                meta=meta
            ) # type: ignore

    # ------------------------------------------------------------------ #
    #                       GUI
    # ------------------------------------------------------------------ #
    async def request_review(self, payload: dict) -> dict:
        rid = payload["id"]
        fut = self.loop.create_future()
        self._review_waiters[rid] = fut
        await self._review_queue.put(payload)
        result: dict = await fut
        return result

    def resolve_review(self, rid: str, decision: dict):
        fut = self._review_waiters.pop(rid, None)
        if fut is None:
            return
        if not fut.done():
            self.loop.call_soon_threadsafe(fut.set_result, decision)

    @property
    def review_queue(self):
        return self._review_queue

    def launch_gui(self):
        if self._gui_launched:
            logger.info("[PerceptionModule.launch_gui] GUI already launched.")
            return

        from .perception_gui import PerceptionGUI

        def start_gui():
            root = tk.Tk()
            gui = PerceptionGUI(self, root)
            gui.run_agent_callback = self._run_agent_from_gui
            self._gui_launched = True
            self._gui = gui
            root.mainloop()

        threading.Thread(target=start_gui, daemon=True).start()
        logger.info("[PerceptionModule.launch_gui] GUI launched.")

    def log_to_gui(self, msg: str, channel: str = "log"):
        if hasattr(self, "_gui"):
            self._gui.log_output(msg, target=channel)

    def _run_agent_from_gui(
            self,
            input_text: str
    ):
        if not input_text.strip():
            return {"error": "empty input ignored"}

        import asyncio
        asyncio.run_coroutine_threadsafe(
            self.input_queue.put({"input": input_text.strip()}),
            self.loop
        )
        logger.info("[PerceptionModule._run_agent_from_gui] Task submitted to queue.")
        return {"status": "submitted"}

    # ------------------------------------------------------------------ #
    #                       Call entry point
    # ------------------------------------------------------------------ #
    def __call__(
            self,
            raw_input: str | Dict[str, Any],
            agent=None
    ) -> Dict[str, Any]:
        if isinstance(raw_input, str):
            text = raw_input.strip()
            meta: Dict[str, Any] = {}
        else:
            text = raw_input.get("input", "").strip()
            meta = {k: v for k, v in raw_input.items() if k != "input"}

        if not text:
            logger.warning("[PerceptionModule.__call__] Empty input text received.")
            return {"events": []}

        mem_item = self._parse_generic_auto(text, meta)

        logger.info("[PerceptionModule.__call__] Memory item created and returned.")
        return {"events": [mem_item]}
