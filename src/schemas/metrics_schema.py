"""
@File: metrics_schema$.py
@Author: 10045
@Date: 2025/7/20
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
from typing import Optional
from pydantic import BaseModel, Field

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: IndustrialFeedbackMetrics
# ===================================================================
class IndustrialFeedbackMetrics(BaseModel):
    """
    General feedback metric structure for industrial manufacturing tasks.
    Applicable to welding, assembly, inspection, handling, etc.
    Useful for evaluating strategy performance, reward computation, and triggering reflection.
    """
    cycle_time: Optional[float] = Field(
        default=None,
        description="Time spent per task cycle (in seconds)"
    )
    defect_rate: Optional[float] = Field(
        default=None,
        description="Defect rate (range: 0.0 to 1.0)"
    )
    batch_success_rate: Optional[float] = Field(
        default=None,
        description="Pass rate for the current product batch (range: 0.0 to 1.0)"
    )
    energy_consumption: Optional[float] = Field(
        default=None,
        description="Energy consumption (in kWh)"
    )
    safety_violation: Optional[bool] = Field(
        default=False,
        description="Indicates whether a safety violation was triggered"
    )

    def is_critical(self) -> bool:
        """
        Determines if metrics indicate a critical condition
        that should trigger reflection or alerting.
        """
        return (
            self.safety_violation is True or
            (self.defect_rate or 0.0) > 0.2 or
            (self.batch_success_rate or 1.0) < 0.7
        )
