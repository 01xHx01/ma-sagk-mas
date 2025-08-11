"""
@File: test_reward_model$.py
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

# ========== Internal Application Modules ==========
from src.utils.reward_model import (
    KPI_NAMES,
    _RISK_IDX,
    _TRUST_IDX,
    W0,
    ProfileWeights,
    scalar_utility,
    make_reward_fn,
)

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
ATOL = 1e-12

# ===================================================================
#                             METHOD
# ===================================================================
def assert_is_prob_vector(vec, atol=1e-12):
    assert np.all(vec >= 0)
    assert abs(vec.sum() - 1.0) < atol

# ===================================================================
#                             MAIN
# ===================================================================
@pytest.mark.parametrize(
    "risk, distrust",
    [
        (0.0, 0.0),            # no adjustment
        (1.0, 0.0),            # full risk aversion
        (0.0, 1.0),            # completely untrustworthy
        (0.6, 0.4),            # mixed
    ],
)
def test_vector_reweights_and_normalises(risk, distrust):
    prof = ProfileWeights(risk_aversion=risk, untrustworthy=distrust)
    w = prof.vector()

    assert_is_prob_vector(w)

    scale_risk  = 1 - risk
    scale_trust = 1 - distrust

    expected = W0.copy()
    expected[_RISK_IDX]  *= scale_risk
    expected[_TRUST_IDX] *= scale_trust
    expected /= expected.sum()

    assert np.allclose(w, expected, atol=ATOL)

def test_vector_idempotent():
    prof = ProfileWeights(risk_aversion=0.5, untrustworthy=0.5)
    first  = prof.vector()
    second = prof.vector()
    assert np.allclose(first, second, atol=ATOL)

def test_scalar_utility_dot_product():
    kpi = np.arange(len(KPI_NAMES)) + 1
    weights = np.ones_like(kpi) / len(kpi)
    expect = np.mean(kpi)
    assert scalar_utility(kpi, weights) == pytest.approx(expect)

def test_scalar_utility_type_cast():
    kpi = np.zeros(len(KPI_NAMES))
    out = scalar_utility(kpi, np.ones_like(kpi))
    assert isinstance(out, float)

def test_reward_fn_basic():
    profiles = {
        "A": ProfileWeights(),
        "B": ProfileWeights(risk_aversion=1.0),
    }
    reward_fn = make_reward_fn(profiles)

    kpis = {
        "A": np.ones(len(KPI_NAMES)),
        "B": np.zeros(len(KPI_NAMES)),
    }
    out = reward_fn(kpis)

    assert out["A"] > out["B"]
    assert set(out) == set(kpis)

def test_reward_fn_uses_cached_weights(monkeypatch):

    profiles = {"P": ProfileWeights()}
    reward_fn = make_reward_fn(profiles)

    monkeypatch.setattr(ProfileWeights, "vector", lambda self: 1 / 0)

    kpi = { "P": np.ones(len(KPI_NAMES)) }
    reward = reward_fn(kpi)
    assert isinstance(reward["P"], float)
