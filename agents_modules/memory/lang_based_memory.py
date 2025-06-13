from __future__ import annotations
import json
import time
from collections import deque
from typing import Any, Dict, List, Optional

from langchain.memory import (
    ConversationBufferWindowMemory,
    ConversationSummaryBufferMemory,
)

try:
    # preferred import since LangChain v0.3
    from langchain_openai import ChatOpenAI  # type: ignore
except ImportError:  # fallback for older LangChain installs
    from langchain_community.chat_models import ChatOpenAI  # type: ignore

# ---- Internal Dependencies ----
from .config import ConfigManager
from .memory_item import MemoryItem
from .semantic_memory import SemanticMemory
from .scenario_memory import ScenarioMemory
from .procedural_memory import ProceduralMemory
from .constants import TYPE_PROCEDURE, TYPE_REFLECTION, TYPE_EPISODIC

# ===================================================================
# Langchain-based memory module
# ===================================================================
class LangMemoryModule:
    """Hierarchical memory system (SM / STM / LTM)."""

    def __init__(self, cfg_mgr: ConfigManager, persist_path: Optional[str] = None):
        # ----- configuration -------------------------------------------------
        self.cfg_mgr = cfg_mgr
        self.cfg = cfg_mgr.get_active()
        self.lambdas = tuple(self.cfg["lambda"])
        self.mus = tuple(self.cfg["mu"])
        self.forget_thr = self.cfg["forget_threshold"]

        # ---- LangChain conversational memories (SM / STM) ----
        self.sm_lang = ConversationBufferWindowMemory(
            k=self.cfg["max_sm"],
            return_messages=False,
            memory_key="history_sm",
            input_key="input",
            output_key="output",
        )
        self.stm_lang = ConversationSummaryBufferMemory(
            llm=ChatOpenAI(model_name=self.cfg["summary_model"], temperature=0),
            max_token_limit=self.cfg["stm_token_limit"],
            memory_key="history",
            return_messages=False,
        )

        # ---- STM deque retained for gating logic ----
        self.stm: deque[MemoryItem] = deque(maxlen=self.cfg["max_stm"])

        # ---- LTM stores ----
        self.semantic = SemanticMemory(self.cfg["vector_model"], self.cfg["embedding_db"])
        self.scenario = ScenarioMemory()
        self.procedure = ProceduralMemory(self.cfg["procedure_db"])

        # persistence
        self.persist_path = persist_path

    # ------------------------------------------------------------------ #
    #                       STM → LTM gated transfer
    # ------------------------------------------------------------------ #
    def _gate_stm(self):
        cand = self.stm.pop()
        if cand.forget_score() >= self.forget_thr:
            self.semantic.add(cand.content, {"mtype": cand.mtype})
        else:
            self.stm.appendleft(cand)

    # ------------------------------------------------------------------ #
    #                       routing to LTM
    # ------------------------------------------------------------------ #
    def _route_event_to_ltm(self, event: Dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "reflection":
            txt = event["payload"]["suggestion"]
            self.semantic.add(txt, {"level": event["payload"]["level"]})
            self.scenario.add(event["payload"]["task_type"], txt)
        elif etype in {"tool_call", TYPE_PROCEDURE}:
            record = {
                "tool": event["tool"],
                "args": event.get("args", {}),
                "result": event.get("result"),
                "ts": event.get("ts", time.time()),
            }
            self.procedure.add(record)
            self.semantic.add(json.dumps(record, ensure_ascii=False), {"mtype": TYPE_PROCEDURE})
        else:
            self.semantic.add(json.dumps(event, ensure_ascii=False), {"mtype": etype or "event"})

    # ------------------------------------------------------------------ #
    #                       public API
    # ------------------------------------------------------------------ #
    def save_dialog_turn(self, user_text: str, assistant_text: str):
        """Helper for typical chat turn (updates SM / STM + LTM)."""
        inputs = {"input": user_text}
        outputs = {"output": assistant_text}
        # update LangChain memories
        self.sm_lang.save_context(inputs, outputs)
        self.stm_lang.save_context(inputs, outputs)
        # also push into STM deque for gating/retention scoring
        item = MemoryItem(
            TYPE_EPISODIC,
            json.dumps({"user": user_text, "assistant": assistant_text}, ensure_ascii=False),
            {"rel": 1.0},
            layer="stm",
            lambdas=self.lambdas,
            mus=self.mus,
        )
        self.stm.appendleft(item)
        if len(self.stm) == self.stm.maxlen:
            self._gate_stm()

    def write_event(self, event: Dict[str, Any]):
        """Generic event writer (non‑dialog)."""
        # Pass interaction events to conversational memories
        if event.get("type") == "interaction":
            inp = {"input": event.get("payload", {}).get("input", "")}
            out = {"output": event.get("payload", {}).get("output", "")}
            self.sm_lang.save_context(inp, out)
            self.stm_lang.save_context(inp, out)
        # Still store in STM deque for scoring / retention
        item = MemoryItem(
            "episodic",
            json.dumps(event, ensure_ascii=False),
            {"rel": 1.0},
            layer="stm",
            lambdas=self.lambdas,
            mus=self.mus,
        )
        self.stm.appendleft(item)
        if len(self.stm) == self.stm.maxlen:
            self._gate_stm()
        # Route to LTM
        self._route_event_to_ltm(event)

    # ------------------------------------------------------------------ #
    #                       retrieval
    # ------------------------------------------------------------------ #
    def retrieve_sm(self) -> str:
        return self.sm_lang.load_memory_variables({}).get("history_sm", "")

    def retrieve_stm(self) -> str:
        return self.stm_lang.load_memory_variables({}).get("history", "")

    def retrieve_semantic(self, query: str, k: int = 3) -> List[str]:
        return [m["text"] for m in self.semantic.query(query, k)]

    def retrieve_scenario(self, query: str, context: str = "", k: int = 3) -> List[str]:
        result = self.scenario.query(query=query, context=context, k=k)
        return result.get("context_chunks", [])

    def retrieve_procedure(self, keyword: str, k: int = 5) -> List[Dict[str, Any]]:
        return self.procedure.query(keyword, k)

    # ------------------------------------------------------------------ #
    #                       state & admin
    # ------------------------------------------------------------------ #
    def get_state(self):
        return {
            "sm_lang_turns": len(self.sm_lang.buffer_as_messages)
            if self.sm_lang.return_messages
            else len(self.sm_lang.buffer.splitlines()),
            "stm_summary_chars": len(getattr(self.stm_lang, "moving_summary_buffer", "")),
            "semantic_vectors": self.semantic.index.ntotal,
            "procedure_records": len(self.procedure.records),
        }

    def reconfigure(self, new_cfg: Dict[str, Any]):
        for k in ["lambda", "mu", "forget_threshold", "max_sm", "stm_token_limit", "summary_model"]:
            if k in new_cfg:
                self.cfg[k] = new_cfg[k]
        self.lambdas = tuple(self.cfg["lambda"])
        self.mus = tuple(self.cfg["mu"])
        self.forget_thr = self.cfg["forget_threshold"]
        # resize STM deque if needed
        self.stm = deque(list(self.stm), maxlen=self.cfg["max_stm"])
        # update SM window size (LangChain class does not allow k update → recreate)
        self.sm_lang = ConversationBufferWindowMemory(
            k=self.cfg["max_sm"],
            return_messages=False,
            memory_key="history_sm",
            input_key="input",
            output_key="output",
        )

    def adjust_param(self, key: str, value: Any):
        self.cfg_mgr.update_param(key, value)
        self.reconfigure(self.cfg_mgr.get_active())

    # ------------------------------------------------------------------ #
    #                       persistence
    # ------------------------------------------------------------------ #
    def close(self):
        self.semantic.flush()
        self.scenario.close()
        self.procedure.save()
        # optional: persist LangChain memories if needed (e.g., to disk)
        # self.sm_lang.clear(); self.stm_lang.clear()

    def save(self):
        self.semantic.flush()
        self.procedure.save()
        if self.persist_path:
            json.dump(
                [it.to_json() for it in list(self.stm)],
                open(self.persist_path, "w", encoding="utf-8"),
                ensure_ascii=False,
            )
