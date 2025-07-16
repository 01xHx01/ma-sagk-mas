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
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
import logging
logger = logging.getLogger(__name__)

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
        logger.info(f"[EventBus.subscribe] Subscribing to event: {event_type}")
        if event_type not in self.listeners:
            self.listeners[event_type] = []
        self.listeners[event_type].append(callback)
        logger.debug(f"[EventBus.subscribe] Callback added. Total listeners for '{event_type}': {len(self.listeners[event_type])}")


    def unsubscribe(
            self,
            event_type: str,
            callback
    ):
        logger.info(f"[EventBus.unsubscribe] Unsubscribing from event: {event_type}")
        if event_type in self.listeners:
            self.listeners[event_type].remove(callback)
            logger.debug(f"[EventBus.unsubscribe] Callback removed. Remaining listeners for '{event_type}': {len(self.listeners[event_type])}")

    def fire(
            self,
            event_type: str,
            data: MemoryItem,
    ):
        logger.info(f"[EventBus.fire] Firing event: {event_type} to {len(self.listeners.get(event_type, []))} listeners.")
        for callback in self.listeners.get(event_type, []):
            try:
                callback(data)
                logger.debug(f"[EventBus.fire] Callback for event '{event_type}' executed successfully.")
            except Exception as e:
                logger.error(f"[EventBus.fire] Error in callback for event '{event_type}': {e}")
