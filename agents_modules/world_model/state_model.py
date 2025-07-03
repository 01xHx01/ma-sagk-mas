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

# ========== Internal Application Modules ==========
from agents_modules.profiling import Profile
from agents_modules.memory.memory_item import MemoryItem
from config import WORLD_MODEL_DEFAULT_CFG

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
    entities: Optional[List[str]] = None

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

        template = """
        You are an industrial agent state manager.

        Here is the current state (strictly JSON):
        {current_state_json}

        Here is a new perception (MemoryItem):
        {memory_item_json}

        Please analyze the perception and update the current state accordingly.
        Output strictly as JSON following this schema:

        {format_instructions}
        """

        self.prompt = PromptTemplate(
            template=template,
            input_variables=["current_state_json", "memory_item_json"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()}
        )

        self.chain = self.prompt | self.llm

    def run_update_state(
            self,
            current_state_json: str,
            memory_item_json: str
    ) -> StateSchema:
        response = self.chain.invoke({
            "current_state_json": current_state_json,
            "memory_item_json": memory_item_json
        })
        parsed_state = self.parser.parse(response)
        return parsed_state

# ===================================================================
#                             CLASS: StateModelV2
# ===================================================================
class StateModel:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
            self,
            profile: Profile,
            llm, # LangChain LLM Object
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

    # ------------------------------------------------------------------ #
    #                       State Management
    # ------------------------------------------------------------------ #
    def extract_state_features(
            self,
            perception_output: MemoryItem,
    ) -> StateSchema:
        perception_output.ts = time.time()
        self._history.append(perception_output)
        current_state_json = self.state.model_dump_json(indent=2)
        perception_json = perception_output.model_dump_json(indent=2)

        new_state = self.llm_module.run_update_state(
            current_state_json,
            perception_json
        )

        self.state = new_state
        state_item = MemoryItem(
            agent_id=self.state.meta.get("agent_name", "agent"),
            task_id=self.state.task_context.task_id or "unknown",
            type="state_update",
            content=f"New state of Agent: {self.state.model_dump()}",
            context=self.state.task_context.event,
            ts = time.time(),
            episodic_id=None,
            source="StateModel",
            status=self.state.task_context.task_status,
            layer="WM",
            meta={"state_snapshot": self.state.model_dump()}
        )

        if self.event_bus:
            self.event_bus.fire(state_item)

        return self.state

    def export_as_memory_item(self) -> MemoryItem:
        return MemoryItem(
            agent_id=self.state.meta.get("agent_name", "agent"),
            task_id=self.state.task_context.task_id or "unknown",
            type="export_current_state",
            content=f"Current state of Agent: {self.state.model_dump()}",
            context=self.state.task_context.event,
            ts = time.time(),
            episodic_id=None,
            source="StateModel",
            status=self.state.task_context.task_status,
            layer="WM",
            meta={"state_snapshot": self.state.model_dump()}
        )

    def reset_internal_state(self) -> None:
        """
        Reset all internal buffers and task context.

        This method clears external inputs, feedback, and external knowledge,
        and resets the task context to prepare the agent for a new session or task.

        Returns:
            None
        """
        self._history.clear()
        self.state.task_context = TaskContext()

    def export_state(self) -> dict:
        """
        Export the current internal state as a dictionary.

        This snapshot can be used for logging, debugging, or state persistence.

        Returns:
            dict: A dictionary representation of the current internal state.
        """
        return self.state.model_dump()

    # ------------------------------------------------------------------ #
    #                       Persistence Interface
    # ------------------------------------------------------------------ #
    def to_json(self) -> str:
        """
        Serialize the current state to a pretty-printed JSON string.

        Returns:
            str: JSON representation of the current internal state.
        """
        return self.state.model_dump_json(indent=2)

    def save(
            self,
            path: Optional[str] = None
    ) -> str:
        """
        Save the current state to a JSON file as a checkpoint.

        If no path is provided, the file will be saved to the default checkpoint directory
        with the current UTC timestamp as the filename.

        Args:
            path (Optional[str]): Custom file path to save the checkpoint. Defaults to None.

        Returns:
            str: Timestamp string used in the saved checkpoint filename.
        """
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if path is None:
            path = WORLD_MODEL_DEFAULT_CFG["CHECKPOINT_DIR"] / self.profile.basic.name / f"{timestamp}.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            f.write(self.to_json())
        return timestamp

    @classmethod
    def load(
            cls,
            profile: Profile,
            llm: LLMModule,
            checkpoint_name: str,
            path: Optional[str] = None,
            max_history: int = WORLD_MODEL_DEFAULT_CFG["MAX_HISTORY"]
    ) -> 'StateModel':
        """
        Load a saved checkpoint from a JSON file and restore a StateModelV2 instance.

        Args:
            profile (Profile): The agent's profile object used to initialize the instance.
            llm (LLMModule): LLM module instance used for processing input.
            checkpoint_name (str): Name of the checkpoint file (without .json suffix).
            path (Optional[str]): Custom full path to the checkpoint file. Defaults to None.
            max_history (int): Maximum number of historical states to retain. Defaults to WORLD_MODEL_DEFAULT_CFG["MAX_HISTORY"].

        Returns:
            StateModelV2: An instance of StateModelV2 restored from the checkpoint.

        Raises:
            FileNotFoundError: If the specified checkpoint file does not exist.
        """
        agent_name = profile.basic.name
        if path is None:
            path = WORLD_MODEL_DEFAULT_CFG["CHECKPOINT_DIR"] / agent_name / f"{checkpoint_name}.json"
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"[StateModelV2] Checkpoint not found: {path}")
        with open(path, "r") as f:
            raw = f.read()
        loaded = StateSchema.model_validate_json(raw)
        instance = cls(profile,llm, max_history=max_history)
        instance.state = loaded
        return instance
