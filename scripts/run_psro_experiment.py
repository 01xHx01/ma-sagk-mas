"""
@File: run_psro_experiment$.py
@Author: 10045
@Date: 2025/8/1
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from __future__ import annotations
import logging
import argparse, asyncio, json, math, random, time, pathlib, copy, logging
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========== Third-Party Packages ==========
from langchain_openai import ChatOpenAI

# ========== Internal Application Modules ==========
from src.agents_modules.world_model.world_model_game import GameWorldModel
from src.agents_modules.world_model.world_model_base import WorldModelBase
from src.utils.shared_action_board import SharedActionBoard
from src.utils.reward_model import ProfileWeights, KPI_NAMES
from src.utils.reward_model import make_reward_fn
from src.agents.game_agents import (
    GameLeaderAgent,
    GamePlayerAgent,
    build_psro_graph,
)
from src.utils.deepseek_llm import DeepSeekLLM
from src.agents_modules.profiling import (
    Profile,
    BasicInfo,
    PsychTraits,
    CooperationStyle,
    RiskTolerance,
    CommunicationStyle,
)
from logs.logging_config import setup_logging

setup_logging()
# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

_IDX_PROFIT, _IDX_SERVICE, _IDX_INV, _IDX_ENERGY, _IDX_RISK, _IDX_TRUST = range(6)

def env_step(a1: str, a2: str) -> Dict[str, List[float]]:
    base = np.array([10.0, 0.95, 1.0, 0.85, 0.05, 0.95])
    v1, v2 = base.copy(), base.copy()
    collision = a1.startswith("move") and a2.startswith("move")
    if collision:
        pen = np.array([-2.0, -0.3, 0, 0, +0.25, 0])
        v1 += pen; v2 += pen
    else:
        rew = np.array([+0.8, +0.04, 0, -0.01, -0.02, 0])
        if a1.startswith("move"):
            v1 += rew
        if a2.startswith("move"):
            v2 += rew
    return {"P1": v1.tolist(), "P2": v2.tolist()}

class SupplyChainEnv:
    def __init__(self):
        self.round = 0
        self.current_player = "P1"
    async def reset(self):
        self.round = 0
        self.current_player = "P1"
        return {"round": self.round}
    async def step(self, joint_action):
        kpi_map = env_step(joint_action["P1"]["move"],
                           joint_action["P2"]["move"])
        self.round += 1
        done = self.round >= 50
        self.current_player = "P1" if self.current_player == "P2" else "P2"
        return ({"round": self.round}, kpi_map[self.current_player],
                done, {})

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
def entropy(p: np.ndarray) -> float:
    p = p[p > 1e-12]
    return float(-(p * np.log(p)).sum()) if p.size else 0.0

if not hasattr(GameWorldModel, "hyper_graph_edge_count"):
    def _edge_ct(self):
        return sum(len(v) for _, v in self.transition_model.graph.adjacency())
    GameWorldModel.hyper_graph_edge_count = _edge_ct  # type: ignore

def build_profile(name: str) -> Profile:
    return Profile(
        basic=BasicInfo(
            name=name, role="agent", capabilities=["observe", "act"], description=""
        ),
        psych=PsychTraits(
            cooperation=CooperationStyle.COOPERATIVE,
            risk_tolerance=RiskTolerance.MEDIUM,
            exploration_rate=0.3,
            communication=CommunicationStyle.CONCISE,
        ),
    )

# ===================================================================
#                             METHOD
# ===================================================================
async def run(outer: int, horizon: int, plot_file: str):
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    wm_core = WorldModelBase(profile=build_profile("world_model"), llm=llm, environment_layout={})
    wm = GameWorldModel(wm_core)
    wm.env = SupplyChainEnv()
    board = SharedActionBoard()

    profiles = {
        "P1": ProfileWeights(0.3, 0.2),
        "P2": ProfileWeights(0.6, 0.1),
    }
    reward_fn = make_reward_fn(profiles)

    leader = GameLeaderAgent(None, wm, board, ["P1", "P2"], profiles, solver_type="alpha_rank")
    players = [
        GamePlayerAgent(build_profile("P1"), wm, board, leader=leader, llm_temperature=0.2),
        GamePlayerAgent(build_profile("P2"), wm, board, leader=leader, llm_temperature=0.2),
    ]

    metrics: list[Dict[str, Any]] = []

    global_round = 0  # ★ ensure unique round_id across outer loops

    for it in range(outer):
        for step in range(horizon):
            snapshot = await wm.export_current_state()

            # —— players call real GPT‑4o via run_once() ——
            await asyncio.gather(
                players[0].run_once({"world_state": snapshot, "loop_count": global_round}),
                players[1].run_once({"world_state": snapshot, "loop_count": global_round}),
            )

            # gather joint actions from board (published inside GamePlayerAgent)
            joint = await board.gather(global_round, {"P1", "P2"})
            a1 = joint["P1"].get("move", "wait")  # ★ safe fallback
            a2 = joint["P2"].get("move", "wait")

            kpi_map = env_step(a1, a2)
            await wm.record_game_transition(
                snapshot,
                joint,
                reward_vec=reward_fn(kpi_map),
                kpi_map=kpi_map,
                sigma_snapshot=leader.psro_state.sigma,
                risk_metrics={},
            )
            global_round += 1  # increment after successful tick

        # —— outer‑loop: calculate rewards on last tick ——
        rewards = reward_fn(kpi_map)
        await leader._update_psro(joint, rewards)

        sigma = leader.psro_state.sigma
        metrics.append({
            "iter": it,
            "R_P1": rewards["P1"],
            "R_P2": rewards["P2"],
            "entropy_P1": entropy(sigma.get("P1", np.array([1]))),
            "entropy_P2": entropy(sigma.get("P2", np.array([1]))),
            "edges": wm.hyper_graph_edge_count(),
        })
        logger.info(
            "Iter %d | R=%.2f/%.2f | edges=%d", it, rewards["P1"], rewards["P2"], metrics[-1]["edges"]
        )

    df = pd.DataFrame(metrics)
    df.to_csv("wm_metrics.csv", index=False)

    # —— plots ——
    base_kpi = env_step("wait", "wait")
    base_R   = reward_fn(base_kpi)
    plt.figure(figsize=(6,4))
    plt.plot(df["iter"], df["R_P1"], label="P1")
    plt.plot(df["iter"], df["R_P2"], label="P2")

    # reference lines
    plt.axhline(base_R["P1"], ls="--", c="C0", alpha=0.6)
    plt.text(df["iter"].iloc[-1]+0.1, base_R["P1"], f"P1 eq≈{base_R['P1']:.2f}", color="C0", va="center")

    plt.axhline(base_R["P2"], ls="--", c="C1", alpha=0.6)
    plt.text(df["iter"].iloc[-1]+0.1, base_R["P2"], f"P2 eq≈{base_R['P2']:.2f}", color="C1", va="center")

    plt.xlabel("outer iteration")
    plt.ylabel("reward")
    plt.grid(); plt.legend()
    plt.tight_layout()
    plt.savefig(plot_file)

    plt.figure(figsize=(6,4))
    plt.plot(df["iter"], df["edges"], marker="s")
    plt.xlabel("outer iteration")
    plt.ylabel("#hyper-edges in WM")
    plt.grid(); plt.tight_layout()
    plt.savefig(plot_file.replace(".png", "_wm.png"))

    logger.info("Saved plots & wm_metrics.csv")

# ===================================================================
#                             MAIN
# ===================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser("Industrial PSRO experiment with real LLM & WM audit")
    ap.add_argument("--outer-iters", type=int, default=20)
    ap.add_argument("--inner-horizon", type=int, default=1)
    ap.add_argument("--plot-out", default="run_llm.png")
    args = ap.parse_args()
    asyncio.run(run(args.outer_iters, args.inner_horizon, args.plot_out))