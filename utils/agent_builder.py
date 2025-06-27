"""
@File: agent_builder$.py
@Author: 10045
@Date: 2025/6/25
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================

# ===================================================================
#                             UTILS & TYPES
# ===================================================================

# ===================================================================
#                             CLASS: ClassName
# ===================================================================

# ------------------------------------------------------------------ #
#                       Constructor
# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
#                       Public API Methods
# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
#                       Internal Methods
# ------------------------------------------------------------------ #

# ---------- ... ----------

# ~~~~~~ ... ~~~~~~

# >>>>>> ... <<<<<<

# ------------------------------------------------------------------ #
#                       Utility Methods / Static Helpers
# ------------------------------------------------------------------ #

# ===================================================================
#                             MAIN
# ===================================================================
from world_model_base import WorldModelBase
from state_model import StateModelV2
from transition_model import TransitionModelV3
from correction_model import CorrectionModel
from world_model_lifecycle import WorldModelLifecycle
from agents_modules.world_model.adapter_registry import AdapterRegistry

def build_agent(profile: "Profile", event_bus=None) -> dict:
    state_model = StateModelV2(profile=profile)

    transition_model = TransitionModelV3()

    correction_model = CorrectionModel(
        transition_model=transition_model,
        event_bus=event_bus
    )

    world_model = WorldModelBase(
        state_model=state_model,
        transition_model=transition_model,
        correction_model=correction_model
    )

    perception_adapter = PerceptionAdapter(perception_module=...)  # 你已有的 PerceptionModule
    memory_adapter = MemoryAdapter(memory_system=..., event_bus=event_bus)
    cognition_adapter = CognitionAdapter(world_model=world_model)
    profile_adapter = ProfileAdapter(memory_system=..., event_bus=event_bus)

    adapter_registry = AdapterRegistry(
        perception_adapter=perception_adapter,
        memory_adapter=memory_adapter,
        cognition_adapter=cognition_adapter,
        profile_adapter=profile_adapter
    )

    lifecycle = WorldModelLifecycle(
        world_model=world_model,
        adapter_registry=adapter_registry,
        event_bus=event_bus
    )

    agent = {
        "profile": profile,
        "world_model": world_model,
        "lifecycle": lifecycle,
        "adapters": adapter_registry
    }

    return agent