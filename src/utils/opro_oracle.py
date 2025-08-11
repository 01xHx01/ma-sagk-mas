"""
@File: opro_oracle$.py
@Author: 10045
@Date: 2025/7/31
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import random, logging, copy, asyncio
from typing import List, Dict, Any
import numpy as np
import json

# ========== Third-Party Packages ==========
from langchain_openai import ChatOpenAI

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
def _sample_from_population(
    pid: str,
    rho: Dict[str, np.ndarray],
    pool: Dict[str, List[str]],
) -> str:
    """Return a prompt θ sampled from σ[pid]; fall back to uniform."""
    if pid not in rho or pid not in pool or not pool[pid]:
        return ""
    probs = rho[pid]
    probs = probs / probs.sum() if probs.sum() > 0 else np.ones_like(probs) / len(probs)
    idx = int(np.random.choice(len(pool[pid]), p=probs))
    return pool[pid][idx]

# ===================================================================
#                             CLASS: OPROBestResponse
# ===================================================================
class OPROBestResponse:
    """Hill‑climb search for the best‑response prompt θ* given the meta-distribution ρ."""
    def __init__(
        self,
        player_id: str,
        profile,
        reward_fn,
        world_model,
        *,
        llm_model: str = "gpt-4o",
        llm_temperature: float = 0.0,
    ):
        self.pid = player_id
        self.profile = profile
        self.reward_fn = reward_fn
        self.wm = world_model
        self.llm = ChatOpenAI(model=llm_model, temperature=0)
        self.env = world_model.env

    # ------------------------------------------------------------------ #
    async def run(
        self,
        sigma_snapshot: Dict[str, np.ndarray],
        *,
        max_iter: int = 5,
        neighbourhood: int = 2,
        rollouts: int = 3,
        policy_pool: Dict[str, List[str]] | None = None,
    ) -> str:
        self.rho = sigma_snapshot
        self.policy_pool = policy_pool or {}

        theta = self._seed_prompt()
        best_R = -np.inf

        for _ in range(max_iter):
            neighbours = [self._mutate(theta) for _ in range(neighbourhood)]
            scores = await asyncio.gather(
                *[self._evaluate(t, rollouts=rollouts) for t in neighbours]
            )
            j = int(np.argmax(scores))
            if scores[j] > best_R:
                theta, best_R = neighbours[j], scores[j]
            else:                                   # plateau
                break

        logger.debug("OPRO(%s) θ*='%s...'  R=%.3f", self.pid, theta[:60], best_R)
        return theta

    # ---------- helpers ------------------------------------------------
    def _build_history(self, k: int = 5) -> str:
        try:
            recs = self.wm.fetch_recent_kpi(self.pid, k)
            if not recs:
                return ""
            lines = [
                f"- r{r['round']}: move={r['move']}, R={r['R']:.2f}"
                for r in recs
            ]
            return "### Recent History\n" + "\n".join(lines)
        except Exception as exc:
            logger.debug("history fetch failed: %s", exc)
            return ""

    def _seed_prompt(self) -> str:
        base = (
            f"SYSTEM: You are Player {self.pid}. "
            f"Risk-aversion λ={self.profile.risk_aversion:.2f}. "
            f"OUTPUT JSON inside FINAL[...] {{'move': 'move_A'|'move_B'|'wait'}}"
        )
        hist = self._build_history()
        return base + ("\n" + hist if hist else "")

    def _mutate(self, prompt: str) -> str:
        """Token-level random replacement (simple OPRO mutation)."""
        tokens = prompt.split()
        if not tokens:
            return prompt
        idx = random.randrange(len(tokens))
        tokens[len(tokens)] = random.choice(
            ["Think step by step", "Use your tools"]
        )
        return " ".join(tokens)

    async def _evaluate(self, theta: str, *, rollouts: int) -> float:
        """Return expected utility of prompt θ."""
        if self.env:                       # ───── env-mode (preferred) ─────
            rets = await asyncio.gather(*[self._rollout(theta) for _ in range(rollouts)])
            return float(np.mean(rets))

        # ───── fallback: KPI sample window ─────
        kpis = self.wm.state_model.recent_kpi(rollouts)
        if not kpis:
            return 0.0
        kpi_vec = np.mean(kpis, axis=0).tolist()
        return self.reward_fn({self.pid: kpi_vec})[self.pid]

    async def _rollout(self, theta: str) -> float:
        """Single episode simulation; requires self.env.* API."""
        obs = await self.env.reset()
        total = 0.0
        done = False

        while not done:
            cur = self.env.current_player
            if cur == self.pid:
                act = self._llm_action(obs, theta)
            else:
                opp_theta = _sample_from_population(cur, self.rho, self.policy_pool)
                act = self._llm_action(obs, opp_theta)
            obs, kpi_vec, done, _ = await self.env.step(act)
            total += self.reward_fn({self.pid: kpi_vec})[self.pid]

        return total

    def _llm_action(self, observation: Any, prompt_theta: str) -> str | Dict:
        try:
            history_block = self._build_history(k=3)
            print(history_block)
            system_part = prompt_theta + ("\n" + history_block if history_block else "")
            user_msg = f"OBS={json.dumps(observation)[:800]}"
            resp = self.llm.invoke(system_part + "\n" + user_msg).content
            json_start = resp.find("FINAL")
            if json_start >= 0:
                json_part = resp[json_start + 5:].strip("[] \n")
                move = json.loads(json_part).get("move", "wait")
            else:
                move = "wait"
            return {"move": move}
        except Exception:
            logger.debug("[OPRO] Fallback to 'wait' due to parse error")
            return {"move": "wait"}