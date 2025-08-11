"""
@File: metasolver_plugings$.py
@Author: 10045
@Date: 2025/7/25
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import functools, operator
import logging
import numpy as np
import math
from typing import Dict, List, Literal, Union
from abc import ABC, abstractmethod

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class MetaSolver(ABC):
    @abstractmethod
    def update(
        self,
        payoff: np.ndarray,
        policy_pool: Dict[str, List[str]],
        sigma: Dict[str, np.ndarray],
        player_order: List[str],
    ) -> Dict[str, np.ndarray]:
        ...

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class _Replicator(MetaSolver):
    def __init__(self, lr: float = 0.15) -> None:
        """
        Replicator dynamics solver.

        Parameters
        ----------
        lr : float
            Learning rate (replication rate of strategies).
        """
        self.lr = lr
        logger.info(f"Initialized Replicator with learning rate = {lr}")

    def update(self, payoff: np.ndarray, pool, sigma: dict, order: list) -> dict:
        """
        Update strategy distributions using discrete-time replicator dynamics.

        Parameters
        ----------
        payoff : np.ndarray
            n-dimensional payoff tensor.
        pool : Any
            Strategy pool (not used, included for interface compatibility).
        sigma : dict
            Player ID → strategy distribution.
        order : list
            List of player IDs in the order of payoff dimensions.

        Returns
        -------
        dict
            Updated sigma dictionary with new strategy profiles.
        """
        dims = payoff.shape
        n_players = len(order)

        # Initialize missing strategy distributions as uniform
        for pid, d in zip(order, dims):
            if pid not in sigma:
                sigma[pid] = np.ones(d) / d
                logger.debug(f"Initialized σ[{pid}] as uniform over {d} strategies")

        # Per-player update
        for axis, pid in enumerate(order):
            num_strategies = dims[axis]
            expected_utilities = np.zeros(num_strategies, dtype=float)

            # Compute expected utility for each strategy
            for s in range(num_strategies):
                slicer: tuple[Union[int, slice], ...] = tuple(
                    s if i == axis else slice(None) for i in range(n_players)
                )
                payoff_slice = payoff[slicer]

                # Compute joint distribution over opponent strategies
                factors = []
                for opp_idx in (i for i in range(n_players) if i != axis):
                    shape = tuple(
                        dims[opp_idx] if opp_idx == i else 1 for i in range(n_players)
                    )
                    factors.append(np.asarray(sigma[order[opp_idx]], dtype=float)
                                   .reshape(shape))

                joint_distribution = functools.reduce(operator.mul,
                                                      np.broadcast_arrays(*factors))

                # Weighted payoff for strategy s
                expected_utilities[s] = np.nansum(
                    payoff_slice * joint_distribution,
                    where=~np.isnan(payoff_slice)
                )

            # Replicator dynamic update
            avg_utility = float(np.dot(np.asarray(sigma[pid], dtype=float),
                                       expected_utilities))
            sigma_new = np.asarray(sigma[pid], dtype=float) * (
                    1 + self.lr * (expected_utilities - avg_utility)
            )
            # Numerical stability: clip and normalize
            sigma_new = np.clip(sigma_new, 1e-9, None)
            sigma_new /= sigma_new.sum()
            sigma[pid] = sigma_new

            logger.debug(f"Updated σ[{pid}] with avg utility = {avg_utility:.4f}")

        logger.info("Strategy update complete via Replicator dynamics.")
        return sigma

class _AlphaRank(MetaSolver):
    def __init__(self, alpha: float = 1.0, max_iter: int = 50_000, tol: float = 1e-12):
        """
        AlphaRank stationary distribution solver.

        Parameters
        ----------
        alpha : float
            Ranking intensity (≥0). Higher values increase preference for better payoffs.
        max_iter : int
            Maximum number of power iteration steps.
        tol : float
            L1 convergence tolerance.
        """
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.min_iter = 50
        logger.info(f"Initialized AlphaRank with alpha={alpha}, max_iter={max_iter}, tol={tol}")

    # ------------ Internal Utility ------------
    @staticmethod
    def _logistic(x):
        """Stable logistic; works for scalar or ndarray."""
        x = np.clip(x, -35.0, 35.0, dtype=float)
        return 1.0 / (1.0 + np.exp(-x))

    def _build_transition(self, payoff: np.ndarray, rho: Dict[str, np.ndarray]) -> Dict[int, Dict[int, float]]:
        """Return row‑stochastic dict for Markov chain over pure profiles."""
        m, n, _ = payoff.shape
        P = m * n
        row_probs: Dict[int, Dict[int, float]] = {p: {} for p in range(P)}

        # simplified binary logit dynamics
        def _index(i, j): return i * n + j
        for i in range(m):
            for j in range(n):
                p = _index(i, j)
                for ii in range(m):
                    if ii == i: continue
                    q = _index(ii, j)
                    delta = payoff[ii, j, 0] - payoff[i,  j, 0]
                    row_probs[p][q] = max(0.0, 1 / (1 + np.exp(-delta)))
                for jj in range(n):
                    if jj == j: continue
                    q = _index(i, jj)
                    delta = payoff[i, jj, 1] - payoff[i,  j, 1]
                    row_probs[p][q] = max(0.0, 1 / (1 + np.exp(-delta)))

                s = sum(row_probs[p].values())
                if s == 0:
                    row_probs[p][p] = 1.0
                else:
                    for q in row_probs[p]:
                        row_probs[p][q] /= s
        return row_probs

    # ------------ Core Algorithm ------------
    def _stationary_distribution(self, payoff: np.ndarray) -> np.ndarray:
        """
        Compute the stationary distribution over the strategy profile space.
        """
        dims = payoff.shape
        n_players = len(dims)
        P = int(np.prod(dims))
        to_coords = np.array(np.unravel_index(np.arange(P), dims)).T  # P x n

        logger.info(f"Computing stationary distribution for shape {dims} ({P} profiles)")

        # Transition probability rows
        row_probs: List[Dict[int, float]] = [{} for _ in range(P)]

        for p_idx, p_coord in enumerate(to_coords):
            u_p = payoff[tuple(p_coord)]
            if np.isnan(u_p):
                row_probs[p_idx][p_idx] = 1.0
                continue

            for axis in range(n_players):
                for alt in range(dims[axis]):
                    if alt == p_coord[axis]:
                        continue
                    q_coord = list(p_coord)
                    q_coord[axis] = alt
                    q_idx = int(np.ravel_multi_index(tuple(q_coord), dims))

                    u_q = payoff[tuple(q_coord)]
                    if np.isnan(u_q):
                        continue

                    delta = u_q - u_p
                    prob = self._logistic(self.alpha * delta)
                    prob /= (n_players * (dims[axis] - 1))  # Normalize
                    row_probs[p_idx][q_idx] = float(prob)

            # Self-loop to ensure stochasticity
            rowsum = sum(row_probs[p_idx].values())
            row_probs[p_idx][p_idx] = max(0.0, 1.0 - rowsum)

        # Power iteration for stationary distribution
        dist = np.full(P, 1.0 / P)
        for iteration in range(self.max_iter):
            new_dist = np.zeros_like(dist)
            for p, transitions in enumerate(row_probs):
                for q, prob in transitions.items():
                    new_dist[q] += dist[p] * prob

            l1_diff = np.linalg.norm(new_dist - dist, ord=1)
            dist = new_dist
            if l1_diff < self.tol:
                logger.info(f"Converged after {iteration + 1} iterations with L1 diff={l1_diff:.2e}")
                break

        else:
            logger.warning(f"Did not converge after {self.max_iter} iterations. "
                           f"Final L1 diff={l1_diff:.2e}")

        dist /= dist.sum()  # Ensure normalization
        return dist

    # ------------ Public Interface ------------
    def update_0(
        self,
        payoff: np.ndarray,
        pool: dict[str, list[str]],
        sigma: dict[str, np.ndarray],
        order: list[str],
    ) -> dict[str, np.ndarray]:
        """
        Return new σ dict in same key order as *order*.
        """
        flat = self._stationary_distribution(payoff)
        ranking_tensor = flat.reshape(payoff.shape)

        new_sigma: dict[str, np.ndarray] = {}
        for axis, pid in enumerate(order):
            marginal = ranking_tensor
            for ax in reversed(range(len(order))):
                if ax != axis:
                    marginal = marginal.sum(axis=ax)

            n_pool = len(pool[pid])
            if marginal.size < n_pool:
                pad = np.full(n_pool - marginal.size, 1e-9)
                marginal = np.concatenate([marginal, pad])
            elif marginal.size > n_pool:
                marginal = marginal[:n_pool]

            if marginal.sum() == 0 or np.isnan(marginal).all():
                marginal = np.full(n_pool, 1.0 / n_pool)
            else:
                marginal = marginal / marginal.sum()

            new_sigma[pid] = marginal.astype(float)

            logger.debug("σ[%s] = %s", pid, new_sigma[pid])

        logger.info("AlphaRank strategy update complete.")
        return new_sigma

    def update(
            self,
            payoff: np.ndarray,  # shape (m,n,2)
            pool: Dict[str, List[str]],
            sigma: Dict[str, np.ndarray] | None,
            order: List[str],  # e.g. ['P1','P2']
    ) -> Dict[str, np.ndarray]:
        """
        Return per‑player stationary distribution.
        """
        m, n, _ = payoff.shape
        P = m * n
        row_probs = self._build_transition(payoff, sigma or {})

        rng = np.random.default_rng()
        dist = rng.random(P)
        dist /= dist.sum()
        for it in range(self.max_iter):
            new = np.zeros_like(dist)
            for p, trans in row_probs.items():
                for q, prob in trans.items():
                    new[q] += dist[p] * prob
            new /= new.sum()
            if it >= self.min_iter and np.linalg.norm(new - dist, 1) < self.tol:
                break
            dist = new

        # row player = order[0]，col player = order[1]
        proj_row = dist.reshape(m, n).sum(axis=1)  # shape (m,)
        proj_col = dist.reshape(m, n).sum(axis=0)  # shape (n,)

        return {order[0]: proj_row, order[1]: proj_col}

# ===================================================================
#                             METHOD
# ===================================================================
def get_meta_solver(kind: Literal["replicator", "alpha_rank"] = "replicator", **kw):
    if kind == "replicator":
        return _Replicator(**kw)
    if kind == "alpha_rank":
        return _AlphaRank(**kw)
    raise ValueError(f"Unknown meta‑solver kind {kind!r}")
