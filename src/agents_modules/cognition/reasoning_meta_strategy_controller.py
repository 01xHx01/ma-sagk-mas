# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import yaml
import logging
from typing import Dict, Any

# ========== Internal Application Modules ==========
from .base_strategy_controller import BaseStrategyController
from config import BASE_DIR

# ===================================================================
#                             Environment & default constants
# ===================================================================
logger = logging.getLogger(__name__)

STRATEGY_CONFIG_PATH = str(BASE_DIR/ "src" /"meta_strategy" /"reasoning_meta_strategy.json")
REWARD_CONFIG_PATH = str(BASE_DIR/ "src" /"meta_strategy" /"industrial_reward_cfg.yaml")
# ===================================================================
#                              UTILS & TYPES
# ===================================================================
def load_reward_config(path=REWARD_CONFIG_PATH):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def compute_structured_industrial_reward(
        feedback,
        weights,
        coefficients,
        threshold_energy
):
    # Safety reward
    R_s = 0.0 if feedback.get('safety_violation', False) else 1.0

    # Target reward (success rate - defect rate)
    success_rate = feedback.get('batch_success_rate', 1.0)
    defect_rate = feedback.get('defect_rate', 0.0)
    R_target = max(0, success_rate - defect_rate)

    # Efficiency reward
    cycle = feedback.get('cycle_time', 100.0)
    R_eff = max(0, (120 - cycle) / 120)  # Assuming 120 is nominal max cycle time

    # Energy reward
    energy = feedback.get('energy_consumption', 50.0)
    R_energy = max(0, (threshold_energy - energy) / threshold_energy)

    # Total reward
    reward = (
        weights.get('w_safety', 1.0) * R_s * coefficients.get('safety', 1.0) +
        weights.get('w_target', 1.0) * R_target * coefficients.get('target', 1.0) +
        weights.get('w_efficiency', 1.0) * R_eff * coefficients.get('efficiency', 1.0) +
        weights.get('w_energy', 1.0) * R_energy * coefficients.get('energy', 1.0)
    )
    return reward

# ===================================================================
#                             CLASS: StrategyMetaController
# ===================================================================
class ReasoningStrategyMetaController(BaseStrategyController):
    """
    Controller for reasoning strategies.
    Uses dynamic reward updates and supports reflection-based adjustments.
    """

    def __init__(self,
                 reasoner_map: Dict[str, Any],
                 cfg_path: str = STRATEGY_CONFIG_PATH,
                 default_weight: float = 1.0):
        super().__init__(reasoner_map, cfg_path, default_weight)

    def update_reasoner(
            self,
            strategy: str,
            reward: float,
            reflection_meta: Dict[str, Any] = None
    ):
        """
        Update reasoner using reward plus optional reflection meta-information.
        """
        self.update_reward(strategy, reward)

        # Dynamic amount based on reward size, capped
        dynamic_amount = min(abs(reward), 0.2)

        if reward >= 0:
            self.reinforce(strategy, amount=dynamic_amount)
        else:
            self.penalize(strategy, amount=dynamic_amount)

        # Optional reflection-based feedback
        if reflection_meta:
            reflection_amount = 0.1
            if reflection_meta.get("success", False):
                self.reinforce(strategy, amount=reflection_amount)
            else:
                self.penalize(strategy, amount=reflection_amount)

        self.decay_weights(decay_factor=0.99)

    # ------------------------------------------------------------------ #
    #                       Event hooks for CognitionBase
    # ------------------------------------------------------------------ #
    def on_result(self, strategy: str, reward: float):
        """Record reward for a finished reasoning step."""
        self.update_reward(strategy, reward)

    def compute_task_feedback_score(self, feedback: dict) -> float:
        """Extract a numeric score from task‑level feedback dict."""
        cfg = load_reward_config()
        weights = cfg['reward_weights']
        coefficients = cfg['reward_coefficients']
        threshold_energy = cfg['threshold_energy']
        return compute_structured_industrial_reward(feedback, weights, coefficients, threshold_energy)