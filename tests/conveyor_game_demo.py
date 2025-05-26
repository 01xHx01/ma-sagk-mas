"""
conveyor_game_demo.py

A minimal demonstration of using LLMEmbeddedAgent for a conveyor‑belt game‑theory scenario.

Scenario
---------
Three conveyor belts (A, B, C) are connected linearly via switches:
A ⇄ B ⇄ C

* Items originate on A.
* Each belt is an agent backed by a large‑language‑model (LLM) via `LLMEmbeddedAgent`.
* On every step each agent chooses to **forward** some items to a neighbour or **hold** them.
* Items delivered to the output at C generate shared value, while holding items incurs a cost.
* Agents have different internal goals (co‑operative vs. selfish), illustrating an iterated, networked
  Prisoner’s‑Dilemma‑style game.

Running the demo prints each agent’s natural‑language decision and the amount delivered per step.

Usage
-----
```bash
python conveyor_game_demo.py
```

Requirements
------------
* `llm_embedded_agent.py` containing the `LLMEmbeddedAgent` class shown in the prompt.
* The `BaseAgent` base class and `utils.llm_client.LLMClient` implementation.

"""
from __future__ import annotations

from typing import Dict, List
from dataclasses import dataclass
from agents.llm_agent import LLMEmbeddedAgent

# -------- Environment -------- #
@dataclass
class ConveyorState:
    """Simple container for the number of items held by a conveyor."""
    items: int = 0


class ConveyorEnv:
    """Iterated game‑theory environment of interconnected conveyor belts."""

    def __init__(
        self,
        topology: Dict[str, List[str]],
        init_items: Dict[str, int],
        max_steps: int = 5,
    ) -> None:
        self.topology = topology  # graph edges between conveyors
        self.conveyors = {
            name: ConveyorState(init_items.get(name, 0)) for name in topology
        }
        self.step_num = 0
        self.max_steps = max_steps
        self.history: list[dict] = []

    # ---------- Helper methods ---------- #
    def _neighbour_status(self, name: str) -> Dict[str, int]:
        return {n: self.conveyors[n].items for n in self.topology[name]}

    def get_observation(self, name: str) -> str:
        """Builds the natural‑language observation passed to the LLM agent."""
        obs = (
            f"Step {self.step_num}. You are conveyor {name}. "
            f"You currently hold {self.conveyors[name].items} item(s). "
            f"Neighbour queues: {self._neighbour_status(name)}.\n\n"
            "Choose one action this step:\n"
            "  • 'forward <neighbour> <k>' — send k (≤ your items) to a connected belt.\n"
            "  • 'hold'                 — keep all items.\n\n"
            "Reward structure: you gain 2 points per item ultimately delivered at output C, "
            "but lose 1 point per item you hold each step."
        )
        return obs

    def apply_action(self, name: str, action: str) -> None:
        """Parses and executes an LLM agent's action string."""
        print(f"[DEBUG] {name} executes: {action}")
        tokens = action.lower().split()
        if not tokens:
            return

        if tokens[0] == "forward" and len(tokens) == 3 and tokens[1] in self.topology[name]:
            try:
                k = int(tokens[2])
            except ValueError:
                return  # ignore malformed integer
            k = max(0, min(k, self.conveyors[name].items))
            if k:
                self.conveyors[name].items -= k
                self.conveyors[tokens[1]].items += k
        # 'hold' needs no explicit state change

    # ---------- Main simulation loop ---------- #
    def step(self, agents: Dict[str, LLMEmbeddedAgent]):
        observations = {n: self.get_observation(n) for n in agents}
        decisions = {n: agents[n].decide(obs) for n, obs in observations.items()}

        for n, dec in decisions.items():
            self.apply_action(n, dec)

        # Items arriving at sink C are considered delivered and removed.
        delivered = self.conveyors["C"].items
        self.conveyors["C"].items = 0

        self.history.append({"decisions": decisions, "delivered": delivered})
        self.step_num += 1

    def run(self, agents: Dict[str, LLMEmbeddedAgent]):
        while self.step_num < self.max_steps:
            self.step(agents)
        return self.history


# -------- Agents -------- #

def build_agents() -> Dict[str, LLMEmbeddedAgent]:
    """Builds three LLM‑backed agents with different intrinsic goals."""
    coop_prompt = (
        "You are a conveyor belt in a production line. Work *together* to maximise total throughput. "
        "Prefer forwarding items if it unblocks upstream belts."
    )

    selfish_prompt = (
        "You are a *self‑interested* conveyor belt. You gain 2 points per item eventually delivered at output C, "
        "but lose 1 point per item in your queue every step. Forward items only when it benefits you."
    )

    return {
        "A": LLMEmbeddedAgent(name="A", system_prompt=coop_prompt),
        "B": LLMEmbeddedAgent(name="B", system_prompt=selfish_prompt),
        "C": LLMEmbeddedAgent(name="C", system_prompt=coop_prompt),
    }


# -------- Demo driver -------- #

def main():
    topology = {
        "A": ["B"],  # A connects to B
        "B": ["A", "C"],  # B connects to A and C
        "C": ["B"],  # C connects to B
    }
    init_items = {"A": 10, "B": 0, "C": 0}

    env = ConveyorEnv(topology, init_items, max_steps=4)
    agents = build_agents()
    history = env.run(agents)

    # --- Pretty print results --- #
    for t, record in enumerate(history):
        print(f"\n=== Step {t} ===")
        for k, v in record["decisions"].items():
            print(f"{k}: {v}")
        print(f"Delivered this step: {record['delivered']}")

    total = sum(r["delivered"] for r in history)
    print(f"\nTotal delivered after {env.max_steps} steps: {total}")


if __name__ == "__main__":
    main()