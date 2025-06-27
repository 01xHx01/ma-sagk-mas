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
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from collections import deque
from pathlib import Path
from datetime import datetime, timezone

# ========== Third-Party Packages ==========
from langchain_core.runnables import RunnableLambda

# ========== Internal Application Modules ==========
from agents_modules.profiling import Profile
from .constants import MAX_HISTORY, CHECK_POINT_DIR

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
    external_inputs: List[Dict[str, Any]] = Field(default_factory=list)
    ext_knowledge: List[Dict[str, Any]] = Field(default_factory=list)
    feedback: List[Dict[str, Any]] = Field(default_factory=list)

# ========== Helpers ==========
def deep_update(target: dict, source: dict):
    for key, value in source.items():
        if isinstance(value, dict) and key in target and isinstance(target[key], dict):
            deep_update(target[key], value)
        else:
            target[key] = value

# ===================================================================
#                             CLASS: StateModelV2
# ===================================================================
class StateModelV2:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
            self,
            profile: Profile,
            max_history: int = MAX_HISTORY
    ):
        self.profile = profile
        self.agent_name = profile.basic.name
        self.state = StateSchema(
            agent_profile=self.profile.to_dict(),
            meta={
                "agent_name": self.agent_name,
            }
        )
        self._external_inputs = deque(maxlen=max_history)
        self._feedback = deque(maxlen=max_history)
        self._ext_knowledge = deque(maxlen=max_history)
        self.current_task_checkpoint = None

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def extract_state_features(
            self,
            perception_output: Dict[str, Any],
    ) -> StateSchema:
        category = perception_output.get("category")
        content = perception_output.get("processed")

        if category == "self_state":
            for field_name in TaskContext.model_fields.keys():
                if field_name in content:
                    setattr(self.state.task_context,
                            field_name,
                            content[field_name])

        elif category == "env_change":
            for field_name in ["event", "location", "entities"]:
                if field_name in content:
                    setattr(self.state.task_context, field_name, content[field_name])

        elif category == "user_input" or category == "agent_msg":
            self._external_inputs.append({
                "category": category,
                "content": content
            })

        elif category == "ext_knowledge":
            self._ext_knowledge.append(content)

        elif category == "feedback":
            self._feedback.append(content)

        self.state.external_inputs = list(self._external_inputs)
        self.state.feedback = list(self._feedback)
        self.state.ext_knowledge = list(self._ext_knowledge)

        return self.state

    def update_state(self, observation: dict) -> None:
        for key, value in observation.items():
            if hasattr(self.state, key):
                if key == "task_context":
                    current_task_context = self.state.task_context.model_dump()
                    deep_update(current_task_context, value)
                    setattr(self.state, key, TaskContext(**current_task_context))
                else:
                    setattr(self.state, key, value)

    def recursion_update_state(self, observation: dict) -> None:
        current_state_dict = self.state.model_dump()
        if "task_context" in observation:
            current_task_context = self.state.task_context.model_dump()
            deep_update(current_task_context, observation["task_context"])
            current_state_dict["task_context"] = TaskContext(**current_task_context)
        deep_update(current_state_dict, observation)
        self.state = StateSchema(**current_state_dict)

    def get_state(self) -> dict:
        return self.state.model_dump()

    def to_json(self) -> str:
        return self.state.model_dump_json(indent=2)

    def reset_state(self) -> None:
        self._external_inputs.clear()
        self._feedback.clear()
        self._ext_knowledge.clear()
        self.state.task_context = TaskContext()

    def save(
            self,
            path: Optional[str] = None
    ) -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if path is None:
            path = CHECK_POINT_DIR / self.agent_name / f"{timestamp}.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            f.write(self.to_json())
        return timestamp

    @classmethod
    def load(
            cls,
            profile: Profile,
            checkpoint_name: str,
            path: Optional[str] = None,
            max_history: int = MAX_HISTORY
    ) -> 'StateModelV2':
        agent_name = profile.basic.name
        if path is None:
            path = CHECK_POINT_DIR / agent_name / f"{checkpoint_name}.json"
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"[StateModelV2] Checkpoint not found: {path}")
        with open(path, "r") as f:
            raw = f.read()
        loaded = StateSchema.model_validate_json(raw)
        instance = cls(profile, max_history=max_history)
        instance.state = loaded
        return instance

# ===================================================================
#                             CLASS: StateModelRunnable
# ===================================================================
class StateModelRunnable(RunnableLambda):
    def __init__(self, state_model: StateModelV2):
        super().__init__(lambda state: state_model.extract_state_features(state).model_dump())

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
    ):
        self.profile = profile
        self.current_state = {
            "agent_profile": {},
            "task_context": {},
            "external_inputs": [],
            "feedback": []
        }

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def extract_state_features(self, perception_data: dict) -> dict:
        self.current_state["agent_profile"] = {
            "role": self.profile.basic.role,
            "capabilities": self.profile.basic.capabilities,
            "psych_traits": {
                "cooperation": self.profile.psych.cooperation.value,
                "risk_tolerance": self.profile.psych.risk_tolerance.value,
                "exploration_rate": self.profile.psych.exploration_rate,
                "communication": self.profile.psych.communication.value
            }
        }

        if "self_state" in perception_data:
            self.current_state["task_context"] = {
                "role": perception_data["self_state"].get("role"),
                "task_status": perception_data["self_state"].get("task_status"),
                "current_action": perception_data["self_state"].get("current_action")
            }
        if "env_change" in perception_data:
            self.current_state["task_context"].update({
                "event": perception_data["env_change"].get("event"),
                "location": perception_data["env_change"].get("location"),
                "entities": perception_data["env_change"].get("entities")
            })

        for key in ["user_input", "agent_msg"]:
            if key in perception_data:
                self.current_state["external_inputs"].append(perception_data[key])

        if "feedback" in perception_data:
            self.current_state["feedback"].append(perception_data["feedback"])

        return self.current_state

    def update_state(self, observation) -> None:
        self.current_state.update(observation)

