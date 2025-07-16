"""
@File: adapter_registry$.py
@Author: 10045
@Date: 2025/6/25
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
import logging
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: AdapterRegistry
# ===================================================================
class AdapterRegistry:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(
        self,
        memory_adapter=None,
        cognition_adapter=None,
        profile_adapter=None
    ):
        self.memory_adapter = memory_adapter
        self.cognition_adapter = cognition_adapter
        self.profile_adapter = profile_adapter

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def get_adapter(self, adapter_name: str):
        logger.info(f"[AdapterRegistry.get_adapter] Getting adapter: {adapter_name}")
        if adapter_name == "memory":
            return self.memory_adapter
        elif adapter_name == "cognition":
            return self.cognition_adapter
        elif adapter_name == "profile":
            return self.profile_adapter
        else:
            logger.error(f"[AdapterRegistry.get_adapter] Unknown adapter requested: {adapter_name}")
            raise ValueError(f"Unknown adapter: {adapter_name}")

    def register_adapter(self, adapter_name: str, adapter_instance):
        logger.info(f"[AdapterRegistry.register_adapter] Registering adapter: {adapter_name}")
        if adapter_name == "memory":
            self.memory_adapter = adapter_instance
        elif adapter_name == "cognition":
            self.cognition_adapter = adapter_instance
        elif adapter_name == "profile":
            self.profile_adapter = adapter_instance
        else:
            logger.error(f"[AdapterRegistry.register_adapter] Unknown adapter: {adapter_name}")
            raise ValueError(f"Unknown adapter: {adapter_name}")
