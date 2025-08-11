"""
@File: test_meta_solvers$.py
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
import math
import pytest

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========
from src.utils.metasolver_plugings import _Replicator, _AlphaRank

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             MAIN
# ===================================================================
def is_prob_dist(vec: np.ndarray, atol=1e-8) -> bool:
    return np.all(vec >= 0) and math.isclose(vec.sum(), 1.0, abs_tol=atol)

def make_sigma_dict(order, dims, rng=None) -> dict:
    rng = rng or np.random.default_rng()
    sigma = {}
    for pid, d in zip(order[::2], dims[::2]):
        v = rng.random(d)
        v /= v.sum()
        sigma[pid] = v
    return sigma

def test_replicator_initial_uniform_and_probability():
    payoff = np.array([[3, 0],
                       [5, 1]], dtype=float)           # Prisoner's-like
    rep = _Replicator(lr=0.1)
    sigma = {}
    out = rep.update(payoff, pool=None, sigma=sigma, order=[0, 1])

    for pid in [0, 1]:
        assert pid in out
        assert is_prob_dist(out[pid])

def test_replicator_direction_of_improvement():
    payoff = np.array([[10, 0],
                       [0, 0]], dtype=float)
    rep = _Replicator(lr=0.5)
    sigma = {0: np.array([0.5, 0.5]),
             1: np.array([0.5, 0.5])}

    out = rep.update(payoff, pool=None, sigma=sigma, order=[0, 1])
    assert out[0][0] > 0.5
    assert is_prob_dist(out[0])
    assert is_prob_dist(out[1])

def test_replicator_nan_safe():
    payoff = np.array([[np.nan, 1],
                       [1,       1]], dtype=float)
    rep = _Replicator()
    sigma = {}
    out = rep.update(payoff, pool=None, sigma=sigma, order=[0, 1])
    for v in out.values():
        assert not np.isnan(v).any()

def test_alpha_rank_stationary_probability():
    payoff = np.array([[4, 1],
                       [2, 3]], dtype=float)   # 2×2
    ar = _AlphaRank(alpha=1.0)
    sigma = ar.update(payoff, pool=None, sigma={}, order=[0, 1])

    for pid in [0, 1]:
        assert is_prob_dist(sigma[pid])

def test_alpha_rank_extreme_alpha_limit():
    payoff = np.array([[4, 4],
                       [2, 3]], dtype=float)
    ar = _AlphaRank(alpha=1e6)
    sigma = ar.update(payoff, pool=None, sigma={}, order=[0, 1])

    assert sigma[0][0] > 0.999

def test_alpha_rank_markov_eigenvector():
    payoff = np.random.randn(3, 2, 2)
    ar = _AlphaRank(alpha=2.0)
    pi_flat = ar._stationary_distribution(payoff)
    P = payoff.size
    dims = payoff.shape
    row_probs = np.zeros((P, P))
    coords = np.array(np.unravel_index(np.arange(P), dims)).T

    for p_idx, p_coord in enumerate(coords):
        u_p = payoff[tuple(p_coord)]
        total = 0.0
        for axis in range(len(dims)):
            for alt in range(dims[axis]):
                if alt == p_coord[axis]:
                    continue
                q_coord = list(p_coord)
                q_coord[axis] = alt
                q_idx = np.ravel_multi_index(q_coord, dims)
                u_q = payoff[tuple(q_coord)]
                delta = u_q - u_p
                prob = 1.0 / (1.0 + math.exp(-2.0 * delta))
                prob /= (len(dims) * (dims[axis] - 1))
                row_probs[p_idx, q_idx] = prob
                total += prob
        row_probs[p_idx, p_idx] = 1.0 - total

    # π P
    prod = pi_flat @ row_probs
    assert np.allclose(prod, pi_flat, atol=1e-10)

def test_alpha_rank_nan_safe():
    payoff = np.array([[np.nan, 2, 0],
                       [1,      0, 3]], dtype=float)
    ar = _AlphaRank(alpha=1.0)
    sigma = ar.update(payoff, pool=None, sigma={}, order=[0, 1])
    for v in sigma.values():
        assert not np.isnan(v).any()

@pytest.mark.parametrize("lr", [0.01, 0.2, 0.99])
def test_replicator_lr_range(lr):
    payoff = np.random.randn(2, 2)
    rep = _Replicator(lr=lr)
    out = rep.update(payoff, None, {}, [0, 1])
    for v in out.values():
        assert is_prob_dist(v)

@pytest.mark.parametrize("alpha", [0.1, 1.0, 10.0])
def test_alpha_rank_alpha_range(alpha):
    payoff = np.random.randn(2, 2)
    ar = _AlphaRank(alpha=alpha)
    out = ar.update(payoff, None, {}, [0, 1])
    for v in out.values():
        assert is_prob_dist(v)