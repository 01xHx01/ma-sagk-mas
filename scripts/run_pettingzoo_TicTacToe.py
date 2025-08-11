from __future__ import annotations

# ===================================================================
#                             IMPORTS
# ===================================================================
import argparse
import itertools
import json
import logging
import random
from collections import defaultdict
from textwrap import dedent
from typing import Any, Callable, List

import matplotlib.pyplot as plt
import numpy as np
from pettingzoo.classic import tictactoe_v3 as ttt_env  # <‑‑ core env, always available

try:
    from langchain_openai import ChatOpenAI  # modern package name
except ImportError:
    from langchain_community.chat_models import ChatOpenAI

# ---------------- Matplotlib defaults --------------------------------
plt.rcParams.update({
    "figure.dpi": 300,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 1.0,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "lines.linewidth": 1.2,
    "savefig.bbox": "tight",
})

# ---------------- logging -------------------------------------------
logger = logging.getLogger("psro")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)

# ===================================================================
#                      CONSTANTS  &  UTILITIES
# ===================================================================
N_ACTIONS = 9  # 3×3 board


def _sample_action(policy: Callable, obs):
    """Helper: make the policy output an *int* in [0,8]."""
    act = policy(obs)
    return int(act)


# ===================================================================
#                      EVALUATE  TWO  POLICIES
# ===================================================================

def evaluate_matchup(
    strat_a: Callable,
    strat_b: Callable,
    rollouts: int = 200,
    *,
    rng=random,
) -> tuple[float, float]:
    """Return *(mean_reward_player0, mean_reward_player1)* over *rollouts* episodes."""
    tot_a = tot_b = 0.0
    for _ in range(rollouts):
        env = ttt_env.env(render_mode=None)
        env.reset(seed=rng.randint(0, 2 ** 32 - 1))
        ra = rb = 0.0
        for agent in env.agent_iter():
            obs, r, term, trunc, _ = env.last()
            if agent == "player_0":
                ra += r
            else:
                rb += r
            if term or trunc:
                env.step(None)
                continue
            act = _sample_action(strat_a if agent == "player_0" else strat_b, obs)
            env.step(act)
        tot_a += ra
        tot_b += rb
    return tot_a / rollouts, tot_b / rollouts


# ===================================================================
#                   Baseline  &  Heuristic Strategies
# ===================================================================

def _make_const_policy(action: int):
    def _pol(_):
        return action

    _pol.__name__ = f"always_{action}"
    return _pol


always_0 = _make_const_policy(0)  # top‑left (rarely good but simple)


def uniform_random(obs):
    mask = obs["action_mask"] if isinstance(obs, dict) else obs[1]
    legal = np.nonzero(mask)[0]
    return int(random.choice(legal))


uniform_random.__name__ = "uniform_random"


def center_first(obs):
    mask = obs["action_mask"] if isinstance(obs, dict) else obs[1]
    if mask[4]:
        return 4  # center
    legal = np.nonzero(mask)[0]
    return int(random.choice(legal))


center_first.__name__ = "center_first"


def corner_first(obs):
    mask = obs["action_mask"] if isinstance(obs, dict) else obs[1]
    corners = [0, 2, 6, 8]
    legal_corners = [c for c in corners if mask[c]]
    if legal_corners:
        return int(random.choice(legal_corners))
    legal = np.nonzero(mask)[0]
    return int(random.choice(legal))


corner_first.__name__ = "corner_first"


BASELINES: List[Callable] = [uniform_random, center_first, corner_first]


# ===================================================================
#                     Best‑Response utilities
# ===================================================================

CANDIDATE_POLICIES = [uniform_random, center_first, corner_first, always_0]


def analytic_best_response(
    sigma: np.ndarray,
    pool: List[Callable],
    payoff: dict[tuple[int, int], float],
    rollouts: int,
) -> Callable:
    """Pick best expected utility among *CANDIDATE_POLICIES*."""
    exp_values = []
    for idx, cand in enumerate(CANDIDATE_POLICIES):
        ci = -(idx + 1)  # negative index key for payoff table
        row = []
        for j, s in enumerate(pool):
            key = (ci, j)
            if key not in payoff:
                ra, rb = evaluate_matchup(cand, s, rollouts)
                payoff[key] = ra
                payoff[(j, key)] = rb
            row.append(payoff[key])
        exp_values.append(float(np.dot(sigma, row)))
    best = CANDIDATE_POLICIES[int(np.argmax(exp_values))]
    logger.debug("Analytic BR = %s", best.__name__)
    return best


_LLM_PROMPT = dedent(
    """
    You are to output **one heuristic policy** for Tic‑Tac‑Toe that best
    responds to the opponent meta‑strategy (frequencies over known
    heuristics). You may assume perfect information and act greedily.

    Opponent frequencies:
    ```json
    {dist_json}
    ```

    Return ONLY JSON:
    {
      "name": "snake_case_name",
      "description": "short text",
      "probabilities": [p0, p1, ..., p8]  # length 9, sums to 1.0 when legal
    }
    """
)


def _parse_llm(text: str):
    try:
        obj = json.loads(text.strip())
        probs = np.asarray(obj["probabilities"], dtype=float)
        if probs.size != 9:
            return None
        probs = probs / probs.sum()
        return obj.get("name", "llm_policy"), probs
    except Exception:
        return None


def llm_best_response(meta_json: str, τ: float) -> Callable | None:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=τ)
    resp = llm.invoke(_LLM_PROMPT.format(dist_json=meta_json))
    parsed = _parse_llm(resp.content)
    if parsed is None:
        return None
    name, probs = parsed

    def _pol(obs, *, _p=probs):
        mask = obs["action_mask"] if isinstance(obs, dict) else obs[1]
        legal = np.nonzero(mask)[0]
        norm_p = _p[legal] / _p[legal].sum()
        return int(random.choices(legal, weights=norm_p, k=1)[0])

    _pol.__name__ = name
    return _pol


# ===================================================================
#                             AlphaRank utils
# ===================================================================

def alpha_rank(M: np.ndarray, λ: float = 5.0) -> np.ndarray:
    k = M.shape[0]
    P = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i != j:
                P[i, j] = np.exp(λ * (M[j, i] - M[i, j]))
    P /= np.where(P.sum(1, keepdims=True) == 0, 1, P.sum(1, keepdims=True))
    w, v = np.linalg.eig(P.T)
    vec = np.abs(np.real(v[:, np.argmin(np.abs(w - 1))]))
    return vec / vec.sum() if vec.sum() else np.full(k, 1 / k)


def shannon_entropy(p: np.ndarray) -> float:
    p = p[p > 1e-12]
    return float(-(p * np.log2(p)).sum()) if p.size else 0.0


# ===================================================================
#                             PSRO LOOP
# ===================================================================

def psro(
    iters: int = 10,
    rollouts: int = 200,
    λ0: float = 5.0,
    λ_decay: float = 0.997,
    τ: float = 0.3,
    plot: str = "psro_tictactoe.png",
    tol: float = 1e-3,
    patience: int = 3,
    br: str = "analytic",
    seed: int | None = None,
):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    pool: List[Callable] = BASELINES[:]
    payoff: dict[tuple[int, int], float] = {}
    log: dict[str, List[Any]] = defaultdict(list)
    prev_sigma: np.ndarray | None = None
    λ = λ0
    stable = 0

    for t in range(iters):
        k = len(pool)
        M = np.zeros((k, k))
        for i, j in itertools.combinations(range(k), 2):
            if (i, j) not in payoff:
                ra, rb = evaluate_matchup(pool[i], pool[j], rollouts)
                payoff[(i, j)], payoff[(j, i)] = ra, rb
            ra = payoff[(i, j)]
            M[i, j], M[j, i] = ra, payoff[(j, i)]
        sigma = alpha_rank(M, λ)
        logger.info("Iter %2d | λ=%.3f | σ=%s", t, λ, np.round(sigma, 3))

        # --- logging ---
        log["iter"].append(t)
        log["entropy"].append(shannon_entropy(sigma))
        delta = np.inf if prev_sigma is None else float(np.abs(
            np.pad(prev_sigma, (0, max(0, len(sigma) - len(prev_sigma)))) - sigma
        ).sum())
        log["delta_sigma"].append(delta)
        prev_sigma = sigma.copy()
        stable = stable + 1 if delta < tol else 0
        log["meta_payoff"].append(float(sigma @ M @ sigma.T))

        meta_json = json.dumps({s.__name__: sigma[i] for i, s in enumerate(pool)}, indent=2)
        if br == "analytic":
            new_pol = analytic_best_response(sigma, pool, payoff, rollouts)
        else:
            new_pol = llm_best_response(meta_json, τ)
            if new_pol is None:
                logger.warning("LLM BR fallback → analytic.")
                new_pol = analytic_best_response(sigma, pool, payoff, rollouts)

        pool.append(new_pol)
        λ *= λ_decay
        if stable >= patience:
            logger.info("Early stop: Δσ < %.1e for %d rounds.", tol, patience)
            break

    # ---------------- metrics & plots ----------------
    import pandas as pd

    df = pd.DataFrame(log)
    df.to_csv("psro_metrics.csv", index=False)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(16, 6))

    # (a) entropy & Δσ
    ln1 = axL.plot(df["iter"], df["entropy"], marker="o", label="Entropy")[0]
    axL.set_xlabel("Iteration"); axL.set_ylabel("Entropy $H(σ)$")
    axL.grid(ls=":", lw=0.6)
    axL_t = axL.twinx()
    ln2 = axL_t.plot(df["iter"], df["delta_sigma"], ls="--", c="tab:red", marker="s", label=r"$‖Δσ‖_1$")[0]
    axL_t.set_ylabel(r"$‖Δσ‖_1$", color="tab:red"); axL_t.tick_params(axis="y", colors="tab:red")
    axL.legend(handles=[ln1, ln2], loc="upper left", frameon=False)

    # (b) meta‑payoff
    axR.plot(df["iter"], df["meta_payoff"], marker="^", c="tab:green")
    axR.axhline(0, color="gray", lw=0.7, ls=":")
    axR.set_xlabel("Iteration"); axR.set_ylabel(r"$σ^T M σ$")
    axR.grid(ls=":", lw=0.6)

    fig.suptitle(f"PSRO‑AlphaRank on Tic‑Tac‑Toe (BR={br}, rollouts={rollouts})", y=1.05, fontsize=11)
    fig.tight_layout()
    fig.savefig(plot, dpi=300)
    logger.info("Saved metrics → psro_metrics.csv & %s", plot)


# ===================================================================
#                                CLI
# ===================================================================

if __name__ == "__main__":
    p = argparse.ArgumentParser("PSRO‑AlphaRank demo (Tic‑Tac‑Toe)")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--rollouts", type=int, default=200)
    p.add_argument("--lambda0", type=float, default=5.0)
    p.add_argument("--lambda-decay", type=float, default=0.997)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--plot", default="psro_tictactoe.png")
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--br", choices=["analytic", "llm"], default="analytic")
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    psro(
        a.iters,
        a.rollouts,
        a.lambda0,
        a.lambda_decay,
        a.temperature,
        a.plot,
        a.tol,
        a.patience,
        a.br,
        a.seed,
    )