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

# ========== Internal Application Modules ==========
from src.schemas.memory_item import MemoryItem

# ===================================================================
#                   Environment & default constants
# ===================================================================
import logging
logger = logging.getLogger(__name__)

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
        logger.info(
            "[MemoryFilter] Initialized with thresholds - quality: %.2f, privacy: %.2f, value: %.2f, keywords: %s",
            self.quality_threshold, self.privacy_threshold, self.value_threshold, self.sensitive_keywords
        )

    def filter(self, item: MemoryItem) -> bool:
        logger.debug("[MemoryFilter] Filtering item: %s", item.content[:50].replace("\n", " ") + ("..." if len(item.content) > 50 else ""))
        item.update_item_scores()

        if self._is_sensitive(item.content):
            logger.warning("[MemoryFilter] Detected sensitive content, forcing privacy_score=0.0 for item: %s", item.content[:50] + ("..." if len(item.content) > 50 else ""))
            item.privacy_score = 0.0

        passed = (
            item.quality_score >= self.quality_threshold and
            item.privacy_score >= self.privacy_threshold and
            item.value_score >= self.value_threshold
        )

        logger.debug(
            "[MemoryFilter] Scores — quality: %.2f, privacy: %.2f, value: %.2f; Passed: %s",
            item.quality_score, item.privacy_score, item.value_score, passed
        )
        return passed

    def _is_sensitive(self, text: str) -> bool:
        lowered = text.lower()
        is_sensitive = any(k in lowered for k in self.sensitive_keywords)
        if is_sensitive:
            logger.debug("[MemoryFilter] Content marked as sensitive by keywords match.")
        return is_sensitive
