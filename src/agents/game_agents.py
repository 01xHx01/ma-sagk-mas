"""
@File: game_agent$.py
@Author: 10045
@Date: 2025/7/25
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import asyncio
import logging
import textwrap
import numpy as np
import json, random
import copy
from typing import List, Dict, Any, Literal
from dataclasses import dataclass, field
from pydantic import BaseModel, ConfigDict

# ========== Third-Party Packages ==========
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

# ========== Internal Application Modules ==========
from .base_langgraph_agent import GraphAgent
from src.agents_modules.world_model.world_model_game import GameWorldModel
from src.utils.shared_action_board import SharedActionBoard
from src.utils.reward_model import ProfileWeights, make_reward_fn
from src.utils.metasolver_plugings import get_meta_solver
from src.utils.opro_oracle import OPROBestResponse
from src.agents_modules.profiling import Profile

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                             UTILS & TYPES
# ===================================================================
@dataclass
class PSROState:
    """Container passed around LangGraph edges each round."""
    policy_pool: Dict[str, List[str]] = field(default_factory=dict)
    payoff: np.ndarray | None = None              # shape (#σ₁, …, #σₙ)
    sigma: Dict[str, np.ndarray] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)

class GameTurnInput(BaseModel):
    world_snapshot: Dict[str, Any]
    psro_state: PSROState | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

class GameTurnOutput(BaseModel):
    joint_action: Dict[str, Dict]
    rewards: Dict[str, float]
    psro_state: PSROState

    model_config = ConfigDict(arbitrary_types_allowed=True)

# ===================================================================
#                             METHOD
# ===================================================================

# ===================================================================
#                             CLASS: GameLeaderAgent
# ===================================================================
class GameLeaderAgent(GraphAgent):
    """Coordinates game turns, scores outcomes, and updates the meta‑solver."""

    _MAX_SNAPSHOT_CHARS: int = 2000  # Truncate world snapshots to fit model context

    # ---------------------------------------------------------------------
    # Initialization
    # ---------------------------------------------------------------------
    def __init__(
        self,
        profile: "LeaderProfile",  # type: ignore[valid-type]
        world_model: GameWorldModel,
        shared_board: SharedActionBoard,
        player_ids: List[str],
        player_profiles: Dict[str, ProfileWeights],
        *,
        solver_type: Literal["replicator", "alpha_rank"],
    ) -> None:
        """Create a leader agent.
        """
        super().__init__(profile, world_model)

        self.shared_board = shared_board
        self.player_ids: List[str] = sorted(player_ids)
        self.profiles = player_profiles
        self.reward_fn = make_reward_fn(player_profiles)
        self.meta_solver = get_meta_solver(solver_type)

        # PSRO bookkeeping
        self.psro_state = PSROState()
        self.psro_state.policy_pool = {
            pid: [] for pid in self.player_ids
        }
        for pid in self.player_ids:
            pool_size = len(self.psro_state.policy_pool[pid])
            if pool_size and not self.psro_state.sigma[pid]:
                self.psro_state.sigma[pid] = [1.0 / pool_size] * pool_size

        self.round_counter: int = 0

        logger.info("Initialized %s with players=%s and solver=%s", self.__class__.__name__, self.player_ids, solver_type)

    # ---------------------------------------------------------------------
    # Helper methods
    # ---------------------------------------------------------------------
    async def _gather_actions(self) -> Dict[str, Dict[str, Any]]:
        """Collect joint actions for the current round from all players."""
        actions = await self.shared_board.gather(self.round_counter, set(self.player_ids))
        logger.debug("Gathered actions for round %d: %s", self.round_counter, actions)
        self.round_counter += 1
        return actions

    def _calc_reward(self, world_state: Dict[str, Any]) -> Dict[str, float]:
        """Compute per‑player rewards from the world state's KPI section."""
        kpi_map: Dict[str, List[float]] = world_state["kpi"]
        if set(kpi_map) != set(self.player_ids):
            if len(kpi_map) == 1:
                vec = next(iter(kpi_map.values()))
                for pid in self.player_ids:
                    kpi_map.setdefault(pid, vec)

        rewards = self.reward_fn(kpi_map)
        logger.debug("Computed rewards: %s", rewards)
        return rewards

    # ---------------------------------------------------------------------
    # LangGraph node implementations
    # ---------------------------------------------------------------------
    async def _node_initialize(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Export the current world snapshot and attach σ for player prompts."""
        snapshot = await self.world_model.export_current_state()
        snapshot["psro_sigma"] = copy.deepcopy(self.psro_state.sigma)

        # Truncate snapshot if needed to avoid LLM context overflow
        state.update({"world_state": snapshot, "status": "running"})
        logger.debug("Initialization node produced world snapshot (truncated)")
        return state

    async def _node_score(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Score a single game turn and update meta‑solver state."""
        # 1. Collect joint action --------------------------------------------------------------
        joint_action = await self._gather_actions()

        # 2. Calculate rewards ----------------------------------------------------------------
        rewards = self._calc_reward(state["world_state"])

        # 3. Record transition ----------------------------------------------------------------
        await self.world_model.record_game_transition(
            src_state=state["world_state"],
            joint_action=joint_action,
            reward_vec=rewards,
            sigma_snapshot=self.psro_state.sigma,
            risk_metrics={},  # Optional extension
        )
        logger.info("Recorded game transition for round %d", self.round_counter - 1)

        # 4. Update PSRO -----------------------------------------------------------------------
        await self._update_psro(joint_action, rewards)

        # 5. Write back to LangGraph state -----------------------------------------------------
        state["psro_state"] = self.psro_state
        state["output"] = GameTurnOutput(joint_action=joint_action, rewards=rewards, psro_state=self.psro_state)
        state["status"] = "done"
        return state

    # ---------------------------------------------------------------------
    # PSRO update routine
    # ---------------------------------------------------------------------
    async def _update_psro(self, joint, rewards) -> None:
        idxs = {}                                    # {pid: index}
        for pid in self.player_ids:
            theta = joint[pid]["prompt_theta"]
            pool = self.psro_state.policy_pool[pid]
            if theta not in pool:
                pool.append(theta)
            idxs[pid] = pool.index(theta)

        m = len(self.psro_state.policy_pool[self.player_ids[0]])
        n = len(self.psro_state.policy_pool[self.player_ids[1]])

        if self.psro_state.payoff is None:
            self.psro_state.payoff = np.full((m, n, 2), np.nan)
        else:                                        # 扩维
            m0, n0, _ = self.psro_state.payoff.shape
            if m > m0 or n > n0:
                new = np.full((m, n, 2), np.nan)
                new[:m0, :n0, :] = self.psro_state.payoff
                self.psro_state.payoff = new

        i, j = idxs[self.player_ids[0]], idxs[self.player_ids[1]]
        self.psro_state.payoff[i, j, 0] = rewards[self.player_ids[0]]
        self.psro_state.payoff[i, j, 1] = rewards[self.player_ids[1]]

        if self.psro_state.sigma is None:
            self.psro_state.sigma = {
                pid: np.ones(len(self.psro_state.policy_pool[pid]))
                / len(self.psro_state.policy_pool[pid])
                for pid in self.player_ids
            }
        else:
            for pid in self.player_ids:
                diff = len(self.psro_state.policy_pool[pid]) - len(self.psro_state.sigma[pid])
                if diff > 0:
                    self.psro_state.sigma[pid] = np.concatenate(
                        [self.psro_state.sigma[pid], np.full(diff, 1e-6)]
                    )
                    self.psro_state.sigma[pid] /= self.psro_state.sigma[pid].sum()

        self.psro_state.sigma = self.meta_solver.update(
            payoff=np.nan_to_num(self.psro_state.payoff, nan=0.0),
            pool=self.psro_state.policy_pool,
            sigma=self.psro_state.sigma,
            order=self.player_ids,
        )

        async def _br_for(pid: str):
            oracle = OPROBestResponse(
                player_id=pid,
                profile=self.profiles[pid],
                reward_fn=self.reward_fn,
                world_model=self.world_model,
            )
            theta_star = await oracle.run(self.psro_state.sigma, policy_pool=self.psro_state.policy_pool)
            self.psro_state.policy_pool[pid].append(theta_star)

        await asyncio.gather(*[_br_for(pid) for pid in self.player_ids])

    async def _update_psro_0(self, joint_action: Dict[str, Dict[str, Any]], reward_vec: Dict[str, float]) -> None:
        """Update the policy pool, payoff tensor, and meta‑strategy σ."""
        # a) Extend policy pool per player -----------------------------------------------------
        for pid, act in joint_action.items():
            key = json.dumps(act, sort_keys=True)
            self.psro_state.policy_pool.setdefault(pid, [])
            if key not in self.psro_state.policy_pool[pid]:
                self.psro_state.policy_pool[pid].append(key)
                logger.debug("Added new policy for player %s: %s", pid, key)

        # b) Ensure payoff tensor shape matches pool dimensions --------------------------------
        dims = [len(self.psro_state.policy_pool[pid]) for pid in self.player_ids]
        if self.psro_state.payoff is None:
            self.psro_state.payoff = np.full(dims, np.nan)
            logger.debug("Initialized payoff tensor with dims=%s", dims)
        else:
            pad_width = [(0, d - self.psro_state.payoff.shape[i]) for i, d in enumerate(dims)]
            if any(pw[1] > 0 for pw in pad_width):
                self.psro_state.payoff = np.pad(self.psro_state.payoff, pad_width, constant_values=np.nan)
                logger.debug("Resized payoff tensor to dims=%s", dims)

        # c) Write a scalar payoff entry (extendable to vector rewards) ---------------------------
        idx = tuple(
            self.psro_state.policy_pool[pid].index(
                json.dumps(joint_action[pid], sort_keys=True)
            )
            for pid in self.player_ids
        )
        self.psro_state.payoff[idx] = float(np.mean(list(reward_vec.values())))

        logger.debug("Updated payoff[%s] = %.3f", idx, self.psro_state.payoff[idx])

        # d) Update meta‑strategy σ via solver --------------------------------------------------
        self.psro_state.sigma = self.meta_solver.update(
            self.psro_state.payoff,
            self.psro_state.policy_pool,
            self.psro_state.sigma,
            self.player_ids,
        )

        async def _br_for(pid: str):
            oracle = OPROBestResponse(
                player_id=pid,
                profile=self.profiles[pid],
                reward_fn=self.reward_fn,
                world_model=self.world_model,
            )
            theta_star = await oracle.run(self.psro_state.sigma)
            if theta_star not in self.psro_state.policy_pool[pid]:
                self.psro_state.policy_pool[pid].append(theta_star)

        await asyncio.gather(*[_br_for(p) for p in self.player_ids])
        logger.info("Updated σ: %s", self.psro_state.sigma)

    # ---------------------------------------------------------------------
    # Graph construction
    # ---------------------------------------------------------------------
    def build_graph(self):  # noqa: D401 (imperative mood for graph builders)
        """Compile the LangGraph representing the leader's control flow."""
        graph = StateGraph(self.AgentState)
        graph.set_entry_point("initialize")
        graph.add_node("initialize", self._node_initialize)
        graph.add_node("score", self._node_score)
        graph.add_edge("initialize", "score")
        graph.add_edge("score", END)

        logger.debug("Leader graph compiled with nodes: %s", graph.nodes)
        return graph.compile()

# ===================================================================
#                             CLASS: GamePlayerAgent
# ===================================================================
class GamePlayerAgent(GraphAgent):
    """An agent that generates game actions using an LLM with the ReAct strategy."""

    #: Truncate snapshot length to avoid exceeding model context limits
    _MAX_SNAPSHOT_CHARS: int = 2000

    def __init__(
        self,
        profile: Profile,  # type: ignore[valid-type]  # Provided elsewhere in the codebase
        world_model: GameWorldModel,
        shared_board: SharedActionBoard,
        *,
        leader: "GameLeaderAgent",
        llm_temperature: float = 0.2,
    ) -> None:
        """Initialize the agent.

        Args:
            profile: The player's profile containing role and personality traits.
            world_model: An abstraction of the game world used by the agent.
            shared_board: A queue-like board for publishing actions.
            llm_temperature: Sampling temperature for the LLM (0 = deterministic).
        """
        super().__init__(profile, world_model)
        self.shared_board = shared_board
        self.leader = leader
        self.llm = ChatOpenAI(model="gpt-4o", temperature=llm_temperature)

        logger.debug("Initialized %s with temperature=%.2f", self.__class__.__name__, llm_temperature)

    async def _apply_action_to_state(self, action: Dict[str, Any]) -> None:
        import copy, json
        src_state = await self.world_model.export_current_state()

        dst_state = copy.deepcopy(src_state)
        dst_state.setdefault("task_context", {})
        dst_state["task_context"]["current_action"] = action.get("move", "wait")

        await self.world_model.record_transition(
            source_state_dict=src_state,
            action=json.dumps(action, sort_keys=True),
            target_state_dict=dst_state,
            probability=1.0,
            reward=0.0,
        )
        self.world_model.state_model.state.task_context.current_action = action

    # ---------------------------------------------------------------------
    # ReAct utilities
    # ---------------------------------------------------------------------
    async def _llm_generate_action(
        self,
        world_state: Dict[str, Any],
        strategy_prompt: str,
    ) -> Dict[str, Any]:
        """Call GPT-4o using ReAct; system prompt = strategy_prompt."""
        system_msg = ("system", strategy_prompt)

        snapshot = json.dumps(world_state, indent=2)[: self._MAX_SNAPSHOT_CHARS]
        user_content = textwrap.dedent(
            f"""
            ## Current World State
            {snapshot}

            Reply with exactly one line:
            FINAL[{{"move":"move_A"|"move_B"|"wait"}}]
            """
        )
        user_msg = ("user", user_content)

        response = await self.llm.ainvoke([system_msg, user_msg])
        text = response.content.strip()

        try:
            json_str = text.split("FINAL[", 1)[1].split("]", 1)[0]
            return json.loads(json_str)
        except Exception as exc:
            logger.warning("%s failed to parse LLM output (%s). raw: %s", self.profile.basic.name, exc, text)
            return {"move": "wait"}

    # ---------------------------------------------------------------------
    # LangGraph node implementation
    # ---------------------------------------------------------------------
    async def _node_perceive_act(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Perceive the current state and act, then publish the result."""
        logger.debug("Node 'perceive_act' received state: %s", state)

        pid = self.profile.basic.name
        pool = self.leader.psro_state.policy_pool.get(pid, [])
        sigma = self.leader.psro_state.sigma.get(pid)

        # sample θ
        if pool:
            if sigma is not None and len(sigma) == len(pool):
                prompt_theta = random.choices(pool, weights=sigma.tolist(), k=1)[0]
            else:
                prompt_theta = random.choice(pool)
        else:
            prompt_theta = "You are a supply-chain agent. Choose your move carefully."
        # LLM call
        raw  = await self._llm_generate_action(state["world_state"], prompt_theta)
        action = {**raw, "prompt_theta": prompt_theta}

        # publish
        await self._apply_action_to_state(raw)
        await self.shared_board.publish(state["loop_count"], pid, action)

        # update state for downstream edges
        state["output"] = {"action": action}
        state["status"] = "done"
        return state

    # ---------------------------------------------------------------------
    # Graph construction
    # ---------------------------------------------------------------------
    def build_graph(self):  # noqa: D401 (imperative mood for graph builders)
        """Compile the LangGraph representing the agent's control flow."""
        graph = StateGraph(self.AgentState)
        graph.set_entry_point("perceive_act")
        graph.add_node("perceive_act", self._node_perceive_act)
        graph.add_edge("perceive_act", END)

        logger.debug("Graph compiled with nodes: %s", graph.nodes)
        return graph.compile()

# ===================================================================
#                             MAIN
# ===================================================================
def build_psro_graph(
    leader: GameLeaderAgent,
    players: List[GamePlayerAgent],
    *,
    max_rounds: int = 10,
):
    """Return a compiled LangGraph that runs a PSRO loop for ``max_rounds``.
    """

    graph = StateGraph(leader.AgentState)

    # ---------------------------------------------------------------------
    # Node: leader_init
    # ---------------------------------------------------------------------
    async def leader_init(state):
        """Initialise loop counter and pass through state."""
        state["loop_count"] = 0
        logger.debug("Initialised loop_count to 0")
        return state

    # ---------------------------------------------------------------------
    # Node: fanout_players (parallel)
    # ---------------------------------------------------------------------
    async def fanout_players(state):
        """Broadcast world state to all player agents and await their actions."""
        world_state = state["world_state"]
        tasks = [
            player.run_once({"world_state": world_state, "loop_count": state["loop_count"]})
            for player in players
        ]
        await asyncio.gather(*tasks)
        logger.debug("Fan‑out complete for loop %d", state["loop_count"])
        return state

    # ---------------------------------------------------------------------
    # Node: leader_score
    # ---------------------------------------------------------------------
    async def leader_score(state):
        """Aggregate actions, compute rewards, and update PSRO state."""
        result = await leader.run_once(
            {
                "world_state": state["world_state"],
                "loop_count": state["loop_count"],
                "psro_state": leader.psro_state,
            }
        )
        turn_out: GameTurnOutput = result["output"]

        # Persist updated σ for players in next round
        state["psro_state"] = turn_out.psro_state

        # NOTE: Replace stub with actual next‑state computation as needed.
        state["world_state"] = state["world_state"]

        state["loop_count"] += 1
        logger.info("Completed scoring for loop %d", state["loop_count"] - 1)
        return state

    # ---------------------------------------------------------------------
    # Conditional edge helper
    # ---------------------------------------------------------------------
    def loop_or_end(state):
        """Return *END* if finished else the *fanout_players* node label."""
        finished = state["loop_count"] >= max_rounds
        if finished:
            logger.info("Reached max_rounds=%d; terminating graph", max_rounds)
        return END if finished else "fanout_players"

    # ---------------------------------------------------------------------
    # Graph wiring
    # ---------------------------------------------------------------------
    graph.set_entry_point("leader_init")
    graph.add_node("leader_init", leader_init)
    graph.add_node("fanout_players", fanout_players)
    graph.add_node("leader_score", leader_score)
    graph.add_conditional_edges("leader_score", loop_or_end)
    graph.add_edge("leader_init", "fanout_players")
    graph.add_edge("fanout_players", "leader_score")

    logger.debug("PSRO graph compiled with max_rounds=%d", max_rounds)
    return graph.compile()