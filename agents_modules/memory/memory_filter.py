"""
@File: memory_filter$.py
@Author: 10045
@Date: 2025/6/26
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from typing import Union

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========
from .memory_item import MemoryItem

# ===================================================================
#                             CLASS: MemoryFilter
# ===================================================================
class MemoryFilter:
    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self,
                 quality_threshold: float = 0.6,
                 privacy_threshold: float = 0.6,
                 value_threshold: float = 0.6,
                 sensitive_keywords: list[str] = None):
        self.quality_threshold = quality_threshold
        self.privacy_threshold = privacy_threshold
        self.value_threshold = value_threshold
        self.sensitive_keywords = sensitive_keywords or [
            "secret", "token", "passwd", "confidential", "auth"
        ]

    def filter(self, item: MemoryItem) -> bool:
        if self._is_sensitive(item.content):
            item.privacy_score = 0.0

        return (
            item.quality_score >= self.quality_threshold and
            item.privacy_score >= self.privacy_threshold and
            item.value_score >= self.value_threshold
        )

    def _is_sensitive(self, text: str) -> bool:
        lowered = text.lower()
        return any(k in lowered for k in self.sensitive_keywords)
