"""
@File: game_agent$.py
@Author: 10045
@Date: 2025/8/5
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

from __future__ import annotations
# ===================================================================
#                               IMPORTS
# ===================================================================
import itertools
import json
import logging
import random
from dataclasses import dataclass, field
from typing import Callable, List, Dict, Any

import numpy as np

try:
    # modern name (jan-2025)
    from langchain_openai import ChatOpenAI
except ImportError:  # fallback for older installs
    from langchain_community.chat_models import ChatOpenAI

logger = logging.getLogger("psro")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-8s | %(message)s")

# ===================================================================
#                               HELPERS
# ===================================================================

def _uniform_random(obs):
    """A universal baseline that respects *action_mask* (PettingZoo)."""
    mask = obs.get("action_mask", obs[1] if isinstance(obs, (list, tuple)) else None)
    legal = np.nonzero(mask)[0]
    return int(random.choice(legal))

_uniform_random.__name__ = "uniform_random"


def _sample_action(policy: Callable, obs):
    return int(policy(obs))


# ===================================================================
#                          CORE  PSRO  UTILITIES
# ===================================================================

def evaluate_matchup(env_fn: Callable[[], Any],
                     strat_a: Callable,
                     strat_b: Callable,
                     rollouts: int = 200,
                     rng=random) -> tuple[float, float]:
    """Average episodic returns (player0, player1) over *rollouts* episodes."""
    tot_a = tot_b = 0.0
    for _ in range(rollouts):
        env = env_fn()
        env.reset(seed=rng.randint(0, 2**32 - 1))
        ra = rb = 0.0
        for agent in env.agent_iter():
            obs, r, term, trunc, _ = env.last()
            if agent == env.possible_agents[0]:
                ra += r
            else:
                rb += r
            if term or trunc:
                env.step(None)
                continue
            act = _sample_action(strat_a if agent == env.possible_agents[0] else strat_b, obs)
            env.step(act)
        tot_a += ra
        tot_b += rb
    return tot_a / rollouts, tot_b / rollouts


# -------------- AlphaRank -----------------

def alpha_rank(M: np.ndarray, λ: float = 5.0) -> np.ndarray:
    k = M.shape[0]
    P = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i != j:
                P[i, j] = np.exp(λ * (M[j, i] - M[i, j]))
    # row-normalize
    P /= np.where(P.sum(1, keepdims=True) == 0, 1, P.sum(1, keepdims=True))
    w, v = np.linalg.eig(P.T)
    vec = np.abs(np.real(v[:, np.argmin(np.abs(w - 1))]))
    return vec / vec.sum() if vec.sum() else np.full(k, 1 / k)


# -------------- Best-response: analytic (heuristic search) ---------

def analytic_best_response(env_fn: Callable[[], Any],
                           sigma: np.ndarray,
                           pool: List[Callable],
                           payoff: Dict[tuple[int, int], float],
                           candidates: List[Callable],
                           rollouts: int) -> Callable:
    expected_vals = []
    for idx, cand in enumerate(candidates):
        ci = -(idx + 1)  # negative index for unique key
        row = []
        for j, s in enumerate(pool):
            key = (ci, j)
            if key not in payoff:
                ra, rb = evaluate_matchup(env_fn, cand, s, rollouts)
                payoff[key] = ra
                payoff[(j, key)] = rb
            row.append(payoff[key])
        expected_vals.append(float(np.dot(sigma, row)))
    best = candidates[int(np.argmax(expected_vals))]
    logger.debug("Analytic BR = %s", best.__name__)
    return best


# -------------- Best-response: LLM prompt --------------------------

_LLM_PROMPT = """
You are tasked with designing a *single-step policy* for a symmetric two-player game.
The game uses integer-encoded actions **0-to-{n_actions-1}**. You see the opponent's
meta-strategy frequencies (sum-to-1 vector over known policies). Return ONE JSON
object with exactly these keys:
{{
  "name"         : "snake_case_name",
  "description"  : "short human readable",
  "probabilities": [p_0, p_1, ...]  # length = {n_actions}, must sum (≈) 1, non-neg
}}
Return **ONLY** the JSON.
Opponent meta-strategy frequencies:
```json
{meta_json}
```
"""


def _parse_llm_policy(text: str, n_actions: int):
    try:
        obj = json.loads(text.strip())
        probs = np.asarray(obj["probabilities"], dtype=float)
        if probs.size != n_actions:
            return None
        # normalise just in case numerical drift
        probs = probs / probs.sum()
        name = obj.get("name", "llm_policy")
        desc = obj.get("description", "")
        return name, desc, probs
    except Exception:
        return None


def llm_best_response(env_fn: Callable[[], Any],
                      meta_json: str,
                      n_actions: int,
                      llm: ChatOpenAI) -> Callable | None:
    prompt = _LLM_PROMPT.format(meta_json=meta_json, n_actions=n_actions)
    resp = llm.invoke(prompt)
    parsed = _parse_llm_policy(resp.content, n_actions)
    if parsed is None:
        logger.warning("LLM parsing failed, got:\n%s", resp.content)
        return None
    name, desc, probs = parsed

    def _pol(obs, *, _p=probs):
        mask = obs.get("action_mask", obs[1] if isinstance(obs, (list, tuple)) else None)
        legal = np.nonzero(mask)[0]
        norm_p = _p[legal] / _p[legal].sum()
        return int(random.choices(legal, weights=norm_p, k=1)[0])

    _pol.__name__ = name
    _pol.__doc__ = desc
    return _pol


# ===================================================================
#                          TRAINER  CLASS
# ===================================================================

@dataclass
class PSROTrainer:
    env_fn: Callable[[], Any]
    iters: int = 10
    rollouts: int = 200
    λ0: float = 5.0
    λ_decay: float = 0.997
    tol: float = 1e-3
    patience: int = 3
    use_llm_br: bool = False
    temperature: float = 0.3
    baseline_policies: List[Callable] = field(default_factory=lambda: [_uniform_random])
    analytic_candidates: List[Callable] | None = None  # if None → baseline_policies

    # internals (populated after train)
    pool: List[Callable] = field(init=False, default_factory=list)
    sigma: np.ndarray = field(init=False, default_factory=lambda: np.array([]))

    def __post_init__(self):
        self.pool = list(self.baseline_policies)
        if self.analytic_candidates is None:
            self.analytic_candidates = list(self.baseline_policies)
        self.n_actions = self.env_fn().action_space(self.env_fn().possible_agents[0]).n
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=self.temperature)

    def train(self):
        payoff: Dict[tuple[int, int], float] = {}
        prev_sigma: np.ndarray | None = None
        λ = self.λ0
        stable = 0
        for t in range(self.iters):
            k = len(self.pool)
            M = np.zeros((k, k))
            # fill payoff matrix symmetrically
            for i, j in itertools.combinations(range(k), 2):
                if (i, j) not in payoff:
                    ra, rb = evaluate_matchup(self.env_fn, self.pool[i], self.pool[j], self.rollouts)
                    payoff[(i, j)], payoff[(j, i)] = ra, rb
                M[i, j] = payoff[(i, j)]
                M[j, i] = payoff[(j, i)]
            self.sigma = alpha_rank(M, λ)
            logger.info("Iter %2d | λ=%.3f | σ=%s", t, λ, np.round(self.sigma, 3))

            # convergence tracking
            delta = np.inf if prev_sigma is None else float(np.abs(
                np.pad(prev_sigma, (0, max(0, len(self.sigma) - len(prev_sigma)))) - self.sigma
            ).sum())
            prev_sigma = self.sigma.copy()
            stable = stable + 1 if delta < self.tol else 0

            # prepare meta json for LLM
            meta_json = json.dumps({s.__name__: float(self.sigma[i]) for i, s in enumerate(self.pool)}, indent=2)
            if self.use_llm_br:
                new_pol = llm_best_response(self.env_fn, meta_json, self.n_actions, self.llm)
                if new_pol is None:
                    logger.warning("LLM BR failed → fallback to analytic.")
                    new_pol = analytic_best_response(self.env_fn, self.sigma, self.pool, payoff,
                                                     self.analytic_candidates, self.rollouts)
            else:
                new_pol = analytic_best_response(self.env_fn, self.sigma, self.pool, payoff,
                                                 self.analytic_candidates, self.rollouts)
            self.pool.append(new_pol)
            λ *= self.λ_decay
            if stable >= self.patience:
                logger.info("Early stop: |Δσ| < %.1e for %d consecutive rounds.", self.tol, self.patience)
                break
        logger.info("Training finished. Pool size = %d", len(self.pool))

    # ----------------------------------------------------------------
    #                  Runtime  meta-policy  sampling
    # ----------------------------------------------------------------
    def sample_action(self, obs):
        """Draw an action from the mixture σ over *pool* (player-0 viewpoint)."""
        idx = int(np.random.choice(len(self.pool), p=self.sigma))
        return _sample_action(self.pool[idx], obs)


# ===================================================================
#                        INFERENCE-TIME  AGENT
# ===================================================================

class PSROAgent:
    """Thin wrapper exposing a `.act(obs) → action` interface."""

    def __init__(self, trainer: PSROTrainer, seat_id: str):
        if trainer.sigma.size == 0:
            raise RuntimeError("Trainer must be trained before creating agents.")
        self.trainer = trainer
        self.seat_id = seat_id

    def act(self, obs):
        return self.trainer.sample_action(obs)

    # optional convenience for PettingZoo `.policy` style
    def __call__(self, obs):
        return self.act(obs)


# ===================================================================
#                             CLI  DEMO
# ===================================================================
if __name__ == "__main__":
    import argparse
    from pettingzoo.classic import tictactoe_v3 as ttt_env

    p = argparse.ArgumentParser("PSRO demo (Tic-Tac-Toe)")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--rollouts", type=int, default=200)
    p.add_argument("--use-llm", action="store_true")
    a = p.parse_args()

    trainer = PSROTrainer(ttt_env.env, iters=a.iters, rollouts=a.rollouts,
                          use_llm_br=a.use_llm, baseline_policies=[_uniform_random])
    trainer.train()

    # quick sanity check vs a random opponent
    def random_policy(obs):
        return _uniform_random(obs)

    ra, rb = evaluate_matchup(ttt_env.env, trainer.pool[0], random_policy, 100)
    print(f"Meta-player vs random: R0={ra:.3f}, R1={rb:.3f}")