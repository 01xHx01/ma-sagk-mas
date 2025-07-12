"""
@File: event_bus$.py
@Author: 10045
@Date: 2025/6/23
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Internal Application Modules ==========
from src.agents_modules.memory.memory_item import MemoryItem

# ===================================================================
#                             CLASS: EventBus
# ===================================================================
class EventBus:
    def __init__(self):
        self.listeners = {}

    def subscribe(
            self,
            event_type: str,
            callback
    ):
        """Register a callback to an event_type."""
        if event_type not in self.listeners:
            self.listeners[event_type] = []
        self.listeners[event_type].append(callback)

    def unsubscribe(
            self,
            event_type: str,
            callback
    ):
        """Unregister a callback."""
        if event_type in self.listeners:
            self.listeners[event_type].remove(callback)

    def fire(
            self,
            event_type: str,
            data: MemoryItem,
    ):
        """Trigger all callbacks for an event_type."""
        for callback in self.listeners.get(event_type, []):
            callback(data)
