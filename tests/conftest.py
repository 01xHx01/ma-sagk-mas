"""
@File: conftest$.py
@Author: 10045
@Date: 2025/7/31
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
import numpy as np
import pytest

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             METHOD
# ===================================================================
@pytest.fixture(autouse=True, scope="session")
def _set_numpy_seed():
    np.random.seed(42)
