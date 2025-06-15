"""
Three-layer memory module (perception-SM / short-term-STM / long-term-LTM)
- Support semantic, situational, and program MemoryItem
- Introduce gated scheduling: forget score s^fgt + retention score s^mem
- Long-term memory is placed in the vector library (FAISS + SentenceTransformer) for semantic retrieval
- Extensible derivative derivation (summary / triplets / skill distillation)
- Read/save JSON configuration and persistence files for easy memory recovery after restart
- λ/μ and other scoring coefficients, thresholds, and window lengths can be adjusted in config.json
- Support JSON persistence (default) or SQLite (optional placeholder)
- LTM vector index (FAISS) is serialized with text storage
- Supports saving multiple named profiles in the same config.json
- Agent can use its own LLM to automatically select or generate profiles based on context
- Supports dynamic fine-tuning of hyperparameters such as λ/μ/threshold and persistence during runtime
"""
from __future__ import annotations
import os
import json
import time
from collections import deque
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")

from instructor import patch
from pydantic import BaseModel, Field, ValidationError

try: # preferred import since LangChain v0.3
    from langchain_openai import ChatOpenAI  # type: ignore
except ImportError:  # fallback for older LangChain installs
    from langchain_community.chat_models import ChatOpenAI  # type: ignore

from openai import OpenAI

# ---- Internal Dependencies ----
from .config import ConfigManager
from .memory_item import MemoryItem
from .semantic_memory import SemanticMemory
from .scenario_memory import ScenarioMemory
from .procedural_memory import ProceduralMemory
from .constants import TYPE_PROCEDURE, TYPE_REFLECTION, TYPE_SCENARIO, TYPE_SEMANTICS


# ========== Pydantic model for structured LLM output ==========
class _MemoryTypeOutput(BaseModel):
    category: str = Field(
        description="memory type: semantics / scenario / procedure",
        pattern="^(semantics|scenario|procedure)$"
    )



# ===================================================================
# Memory Module
# ===================================================================

class MemoryModule:
    """
    Multi-layer memory system
    ├─ SM  : Sensory Memory         (perceptual buffer)
    ├─ STM : Short-Term Memory      (working memory)
    ├─ LTM : Long-Term Memory
         ├─ semantic   (vector)
         ├─ scenario   (graph)
         └─ procedural (json)
    """
    def __init__(
        self,
        cfg_mgr: ConfigManager,        
        persist_path: Optional[str] = None,
    ):
        # Read configuration
        self.cfg_mgr = cfg_mgr
        self.cfg = cfg_mgr.get_active()

        # scoring params
        self.lambdas = tuple(self.cfg["lambda"])
        self.mus = tuple(self.cfg["mu"])
        self.forget_thr = self.cfg["forget_threshold"]

        # Data structure and buffers
        self.sm: deque[MemoryItem] = deque(maxlen=self.cfg["max_sm"])
        self.stm: deque[MemoryItem] = deque(maxlen=self.cfg["max_stm"])

        # LTM stores
        self.semantic = SemanticMemory(self.cfg["vector_model"],
                                       self.cfg["embedding_db"])
        self.scenario = ScenarioMemory()
        self.procedure = ProceduralMemory(self.cfg["procedure_db"])

        # LLM setup (for classification)
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            api_key=API_KEY
        )
        self.raw_client = OpenAI(api_key=API_KEY)
        self.structured_llm = patch(self.raw_client)

        # Persistence location
        self.persist_path = persist_path

    # ------------------------------------------------------------------ #
    #                       Updater
    # ------------------------------------------------------------------ #

    # ---- STM → LTM gated transfer/forget ----
    def _gate_stm(self):
        cand = self.stm.pop()
        if cand.forget_score() >= self.forget_thr:
            self.semantic.add(cand.content, {"mtype": cand.mtype})
        else:
            self.stm.appendleft(cand)

    # ---- event routing ----
    def _classify_event_with_llm(self, event: Dict[str, Any]) -> str:
        """
        Use structured LLM + instructor + OpenAI to classify memory type.
        """
        try:
            prompt = (
                "You are a memory classification module. "
                "Classify the following event into one of: semantic / scenario / procedure. "
                "Return only one of: semantic, scenario, procedure.\n\n"
                f"Event:\n{json.dumps(event, ensure_ascii=False, indent=2)}"
            )

            response: _MemoryTypeOutput = self.structured_llm.chat.completions.create(
                model="gpt-4o",  # use gpt-4o or gpt-3.5-turbo
                response_model=_MemoryTypeOutput,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            category = response.category.lower()
            print(f"[LLM Classification] → {category}")
            return category

        except ValidationError as e:
            print("[ValidationError]", e)
        except Exception as e:
            print("[LLM Classification Failure]", e)

        return "semantic"

    def _route_event_to_ltm(self,
                            event: Dict[str, Any]
                            ) -> None:
        etype = event.get("type")
        if etype == TYPE_REFLECTION:
            # both semantic + scenario
            txt = event["payload"]["suggestion"]
            self.semantic.add(txt, {"level": event["payload"]["level"]})
            self.scenario.add(event["payload"]["task_type"], txt)
            return

        # Use structured LLM to classify memory type
        try:
            classification = self._classify_event_with_llm(event)
            if classification == TYPE_SEMANTICS:
                content = event.get("content") or json.dumps(event, ensure_ascii=False)
                self.semantic.add(content, {"mtype": etype or "event"})
            elif classification == TYPE_SCENARIO:
                context = event.get("context", etype or "default")
                content = event.get("content") or json.dumps(event, ensure_ascii=False)
                self.scenario.add(context,
                                  content,
                                  semantic_type="task")
                print(f"successfully add to scenario.")
            elif classification == TYPE_PROCEDURE:
                record = {
                    "tool": event.get("tool", ""),
                    "args": event.get("args", {}),
                    "result": event.get("result", ""),
                    "ts": event.get("ts", time.time()),
                }
                self.procedure.add(record)
                self.semantic.add(json.dumps(record, ensure_ascii=False),
                                  {"mtype": TYPE_PROCEDURE})
        except Exception as e:
            print(f"[route fallback] Failed to classify, directly added to semantic memory: {e}")
            self.semantic.add(json.dumps(event, ensure_ascii=False),
                              {"mtype": etype or "event"})

    # ------------------------------------------------------------------ #
    #                       public api                       
    # ------------------------------------------------------------------ #
    
    # ---- write ----
    def write_event(self,
                    event: Dict[str, Any]):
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

        self._route_event_to_ltm(event)

    def write_sensory(self, text: str, context: str):
        self.semantic.add(text, {"source": "sensory"})
        self.scenario.add(context, text)

    # ---- retrieve ----
    def retrieve_semantic(self,
                          query: str,
                          k: int = 3
                          ) -> List[str]:
        return [m["text"] for m in self.semantic.query(query, k)]

    def retrieve_scenario(self,
                          query: str,
                          context: str = "",
                          k: int = 3
                          ) -> List[str]:
        try:
            res = self.scenario.query(query=query, context=context, semantic_type="task", k=k)
            return res.get("context_chunks", []) if isinstance(res, dict) else []
        except Exception as err:
            print(f"[Scenario retrieval error] {err}")
            return []

    def retrieve_procedure(self,
                           keyword: str,
                           k: int = 5
                           ) -> List[Dict[str, Any]]:
        return self.procedure.query(keyword, k)

    # ---- state ----
    def get_state(self):
        return {
            "sm": len(self.sm),
            "stm": len(self.stm),
            "semantic_vectors": self.semantic.index.ntotal,
            "procedure_records": len(self.procedure.records),
        }
    
    # ---- dynamic reconfigure ----
    def reconfigure(self,
                    new_cfg: Dict[str, Any]
                    ):
        for k in ["lambda", "mu", "forget_threshold", "max_sm", "max_stm"]:
            if k in new_cfg:
                self.cfg[k] = new_cfg[k]

        self.lambdas = tuple(self.cfg["lambda"])
        self.mus = tuple(self.cfg["mu"])
        self.forget_thr = self.cfg["forget_threshold"]
        
        self.sm = deque(list(self.sm), maxlen=self.cfg["max_sm"])
        self.stm = deque(list(self.stm), maxlen=self.cfg["max_stm"])

    def adjust_param(self, key: str, value: Any):
        self.cfg_mgr.update_param(key, value)
        self.reconfigure(self.cfg_mgr.get_active())

    # ---- cleanup ----
    def close(self):
        self.semantic.flush()
        self.scenario.close()
        self.procedure.save()

    # ------------------------------------------------------------------ #
    #                       Persistence                       
    # ------------------------------------------------------------------ #  
    def save(self):
        # save semantic vectors
        self.semantic.flush()
        self.procedure.save()
        # save STM/SM items json
        if self.persist_path:
            json.dump(
                [it.to_json() for it in list(self.sm)+list(self.stm)],
                open(self.persist_path, "w", encoding="utf-8"),
                ensure_ascii=False,
            )

# ===================================================================
# ...
# ===================================================================

# ========== ... ==========

    # ------------------------------------------------------------------ #
    #                       ...                       
    # ------------------------------------------------------------------ #
    
    # ---- ... ----    