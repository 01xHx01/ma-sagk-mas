"""
@File: reflection_policy$.py
@Author: 10045
@Date: 2025/6/26
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from typing import List

# ========== Internal Application Modules ==========
from agents_modules.memory.memory_item import MemoryItem
from agents_modules.profiling import Profile

# ===================================================================
#                             CLASS: ReflectionPolicy
# ===================================================================
class ReflectionPolicy:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self, profile: Profile):
        exp = profile.psych.exploration_rate
        self.relevance_threshold = 0.6 + 0.4 * exp
        self.value_threshold = 0.8
        self.max_recent = 5

    # ------------------------------------------------------------------ #
    #                       Public API Methods
    # ------------------------------------------------------------------ #
    def should_reflect(self, item: MemoryItem) -> bool:
        return (
            item.relevance_score >= self.relevance_threshold or
            item.value_score >= self.value_threshold
        )

    def select_for_reflection(self, trace: List[MemoryItem]) -> List[MemoryItem]:
        recent_items = trace[-self.max_recent:]
        return [item for item in recent_items if self.should_reflect(item)]
