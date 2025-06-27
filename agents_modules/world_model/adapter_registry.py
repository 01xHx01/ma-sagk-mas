"""
@File: adapter_registry$.py
@Author: 10045
@Date: 2025/6/25
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             CLASS: AdapterRegistry
# ===================================================================
class AdapterRegistry:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
        self,
        perception_adapter=None,
        memory_adapter=None,
        cognition_adapter=None,
        profile_adapter=None
    ):
        self.perception_adapter = perception_adapter
        self.memory_adapter = memory_adapter
        self.cognition_adapter = cognition_adapter
        self.profile_adapter = profile_adapter

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def get_adapter(self, adapter_name: str):
        if adapter_name == "perception":
            return self.perception_adapter
        elif adapter_name == "memory":
            return self.memory_adapter
        elif adapter_name == "cognition":
            return self.cognition_adapter
        elif adapter_name == "profile":
            return self.profile_adapter
        else:
            raise ValueError(f"Unknown adapter: {adapter_name}")

    def register_adapter(self, adapter_name: str, adapter_instance):
        if adapter_name == "perception":
            self.perception_adapter = adapter_instance
        elif adapter_name == "memory":
            self.memory_adapter = adapter_instance
        elif adapter_name == "cognition":
            self.cognition_adapter = adapter_instance
        elif adapter_name == "profile":
            self.profile_adapter = adapter_instance
        else:
            raise ValueError(f"Unknown adapter: {adapter_name}")
