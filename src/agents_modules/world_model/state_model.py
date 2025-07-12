# -*- coding: utf-8 -*-
"""
@File: state_model.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import time
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from collections import deque
from pathlib import Path
from datetime import datetime, timezone

# ========== Third-Party Packages ==========
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain.schema import OutputParserException

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import Profile
from src.agents_modules.memory.memory_item import MemoryItem
from src.prompts.prompt_registry import (
    STATE_UPDATE_PROMPT
)
from config import WORLD_MODEL_DEFAULT_CFG

# ===================================================================
#                     ENVIRONMENT & INITIALIZATION
# ===================================================================
import logging
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================

# ========== Data Schema ==========
class TaskContext(BaseModel):
    role: Optional[str] = None
    task_id: Optional[str] = None
    task_status: Optional[str] = None
    pause_reason: Optional[str] = None
    current_action: Optional[str] = None
    event: Optional[str] = None
    location: Optional[str] = None
    entities: Optional[List[Dict[str, Any]]] = None

class StateSchema(BaseModel):
    meta: Dict[str, Any] = Field(default_factory=lambda: {"agent_name": "unknown"})
    agent_profile: Dict[str, Any] = Field(default_factory=dict)
    task_context: TaskContext = Field(default_factory=TaskContext)
    environment_layout: Dict[str, Any] = Field(default_factory=dict)

# ========== LLMModule Class ==========
class LLMModule:
    def __init__(self, llm):
        """
        :param llm: LangChain LLM 对象，例如 OpenAI(model="gpt-4o")
        """
        self.llm = llm
        self.parser = PydanticOutputParser(pydantic_object=StateSchema)

        self.prompt = PromptTemplate(
            template=STATE_UPDATE_PROMPT,
            input_variables=["current_state_json", "memory_item_json"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()}
        )

        self.chain = self.prompt | self.llm
        logger.info("[LLMModule.__init__] LLMModule initialized.")

    def run_update_state(
            self,
            current_state_json: str,
            memory_item_json: str,
            max_retries: int = 3
    ) -> StateSchema:
        last_exception = None

        for attempt in range(1, max_retries + 1):
            try:
                logger.info(f"[LLMModule.run_update_state] Attempt {attempt}/{max_retries}: Calling LLM to update state.")
                logger.debug(f"[LLMModule.run_update_state] Current state JSON: {current_state_json}")
                logger.debug(f"[LLMModule.run_update_state] Memory item JSON: {memory_item_json}")

                response = self.chain.invoke({
                    "current_state_json": current_state_json,
                    "memory_item_json": memory_item_json
                })

                text = response.content if hasattr(response, "content") else response
                logger.debug(f"[LLMModule.run_update_state] Raw LLM response: {text}")

                parsed_state = self.parser.parse(text)
                logger.info("[LLMModule.run_update_state] LLM response parsed successfully.")
                return parsed_state

            except OutputParserException as e:
                logger.warning(f"[LLMModule.run_update_state] Parse failed on attempt {attempt}. Error: {e}")
                last_exception = e
            except Exception as e:
                logger.error(f"[LLMModule.run_update_state] Unexpected error on attempt {attempt}: {e}")
                last_exception = e

        logger.error("[LLMModule.run_update_state] All retries failed. Raising final exception.")
        raise last_exception

# ===================================================================
#                             CLASS: StateModel
# ===================================================================
class StateModel:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
            self,
            profile: Profile,
            llm,
            max_history: int = WORLD_MODEL_DEFAULT_CFG["MAX_HISTORY"],
            event_bus=None,
    ):
        self.profile = profile
        self.state = StateSchema(
            agent_profile=self.profile.to_dict(),
            meta={
                "agent_name": profile.basic.name,
            }
        )
        self._history = deque(maxlen=max_history)
        self.current_task_checkpoint = None
        self.llm_module = LLMModule(llm)
        self.event_bus = event_bus
        logger.info("[StateModel.__init__] StateModel initialized.")

    # ------------------------------------------------------------------ #
    #                       State Management
    # ------------------------------------------------------------------ #
    def init_from_profile(self) -> dict:
        logger.info("[StateModel.init_from_profile] Initializing state from profile.")
        self.state.agent_profile = self.profile.to_dict()
        self.state.meta = {"agent_name": self.profile.basic.name}

        self.state.task_context = TaskContext(
            role=self.profile.basic.role,
            task_id="init_task",
            task_status="initialized",
            entities=[]
        )

        self._history.clear()
        logger.info("[StateModel.init_from_profile] State initialized and history cleared.")
        return self.state.model_dump()

    def extract_state_features(
            self,
            perception_output: MemoryItem,
    ) -> StateSchema:
        logger.info("[StateModel.extract_state_features] Extracting state features from perception output.")
        perception_output.ts = time.time()
        self._history.append(perception_output)
        logger.debug(f"[StateModel.extract_state_features] Appended perception to history. Current length: {len(self._history)}")

        current_state_json = self.state.model_dump_json(indent=2)
        perception_json = perception_output.model_dump_json(indent=2)

        try:
            new_state = self.llm_module.run_update_state(current_state_json, perception_json)
        except Exception as e:
            logger.error(f"[StateModel.extract_state_features] Failed to update state: {e}")
            raise

        if new_state.task_context.location is None:
            loc = perception_output.meta.get("location")
            new_state.task_context.location = loc or self.state.task_context.location
            logger.debug("[StateModel.extract_state_features] Filled missing location from perception meta.")

        self.state = new_state

        state_item = MemoryItem(
            agent_id=self.state.meta.get("agent_name", "agent"),
            task_id=self.state.task_context.task_id or "unknown",
            type="state_update",
            content=f"New state of Agent: {self.state.model_dump()}",
            context=self.state.task_context.event,
            ts=time.time(),
            episodic_id=None,
            source="StateModel",
            status=self.state.task_context.task_status,
            layer="WM",
            meta={"state_snapshot": self.state.model_dump()}
        )  # type: ignore

        if self.event_bus:
            self.event_bus.fire("state_update", state_item)
            logger.info("[StateModel.extract_state_features] Fired state_update event.")

        logger.info("[StateModel.extract_state_features] State updated successfully.")
        return self.state

    def reset_internal_state(self) -> None:
        logger.info("[StateModel.reset_internal_state] Resetting internal state and history.")
        self._history.clear()
        self.state.task_context = TaskContext()
        logger.info("[StateModel.reset_internal_state] Reset complete.")

    def export_state(self) -> dict:
        logger.info("[StateModel.export_state] Exporting current state as dict.")
        return self.state.model_dump()

    def _export_as_memory_item(self) -> MemoryItem:
        logger.info("[StateModel.export_as_memory_item] Exporting current state as MemoryItem.")
        return MemoryItem(
            agent_id=self.state.meta.get("agent_name", "agent"),
            task_id=self.state.task_context.task_id or "unknown",
            type="export_current_state",
            content=f"Current state of Agent: {self.state.model_dump()}",
            context=self.state.task_context.event,
            ts=time.time(),
            episodic_id=None,
            source="StateModel",
            status=self.state.task_context.task_status,
            layer="WM",
            meta={"state_snapshot": self.state.model_dump()}
        )  # type: ignore

    # ------------------------------------------------------------------ #
    #                       Persistence Interface
    # ------------------------------------------------------------------ #
    def to_json(self) -> str:
        logger.info("[StateModel.to_json] Serializing state to JSON string.")
        return self.state.model_dump_json(indent=2)

    def save(
            self,
            path: Optional[str] = None
    ) -> str:
        logger.info("[StateModel.save] Saving state checkpoint.")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if path is None:
            path = WORLD_MODEL_DEFAULT_CFG["CHECKPOINT_DIR"] / self.profile.basic.name / f"{timestamp}.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(path, "w") as f:
                f.write(self.to_json())
            logger.info(f"[StateModel.save] Checkpoint saved at: {path}")
        except Exception as e:
            logger.error(f"[StateModel.save] Failed to save checkpoint: {e}")
            raise

        return timestamp

    @classmethod
    def load(
            cls,
            profile: Profile,
            llm,
            checkpoint_name: str,
            path: Optional[str] = None,
            max_history: int = WORLD_MODEL_DEFAULT_CFG["MAX_HISTORY"]
    ) -> 'StateModel':
        logger.info(f"[StateModel.load] Loading checkpoint: {checkpoint_name}")
        agent_name = profile.basic.name
        if path is None:
            path = WORLD_MODEL_DEFAULT_CFG["CHECKPOINT_DIR"] / agent_name / f"{checkpoint_name}.json"
        path = Path(path)

        if not path.exists():
            logger.error(f"[StateModel.load] Checkpoint not found: {path}")
            raise FileNotFoundError(f"[StateModel.load] Checkpoint not found: {path}")

        try:
            with open(path, "r") as f:
                raw = f.read()
            loaded = StateSchema.model_validate_json(raw)
            logger.info(f"[StateModel.load] Checkpoint loaded successfully from: {path}")
        except Exception as e:
            logger.error(f"[StateModel.load] Failed to load checkpoint: {e}")
            raise

        instance = cls(profile, llm, max_history=max_history)
        instance.state = loaded
        logger.info("[StateModel.load] StateModel instance created from checkpoint.")
        return instance
