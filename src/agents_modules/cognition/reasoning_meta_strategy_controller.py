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
        config = yaml.safe_load(f)
    logger.debug(f"[Utils] Loaded reward config from {path}: {config}")
    return config

def compute_structured_industrial_reward(
        feedback,
        weights,
        coefficients,
        threshold_energy
):
    logger.debug(f"[Utils] Computing reward from feedback: {feedback}")

    # Safety reward
    R_s = 0.0 if feedback.get('safety_violation', False) else 1.0

    # Target reward
    success_rate = feedback.get('batch_success_rate', 1.0)
    defect_rate = feedback.get('defect_rate', 0.0)
    R_target = max(0, success_rate - defect_rate)

    # Efficiency reward
    cycle = feedback.get('cycle_time', 100.0)
    R_eff = max(0, (120 - cycle) / 120) # 120: Refer to the maximum permissible cycle time

    # Energy reward
    energy = feedback.get('energy_consumption', 50.0)
    R_energy = max(0, (threshold_energy - energy) / threshold_energy)

    logger.debug(
        f"[Utils] Components - Safety: {R_s}, Target: {R_target:.4f}, "
        f"Efficiency: {R_eff:.4f}, Energy: {R_energy:.4f}"
    )

    # Total reward
    reward = (
        weights.get('w_safety', 1.0) * R_s * coefficients.get('safety', 1.0) +
        weights.get('w_target', 1.0) * R_target * coefficients.get('target', 1.0) +
        weights.get('w_efficiency', 1.0) * R_eff * coefficients.get('efficiency', 1.0) +
        weights.get('w_energy', 1.0) * R_energy * coefficients.get('energy', 1.0)
    )

    logger.info(f"[Utils] Computed structured industrial reward: {reward:.4f}")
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
        logger.info(f"[ReasoningStrategyMetaController] Initialized with reasoners: {list(reasoner_map.keys())}")

    def update_reasoner(
            self,
            strategy: str,
            reward: float,
            reflection_meta: Dict[str, Any] = None
    ):
        """
        Update reasoner using reward plus optional reflection meta-information.
        """
        logger.info(f"[ReasoningStrategyMetaController] Updating reasoner '{strategy}' with reward: {reward}")

        self.update_reward(strategy, reward)

        dynamic_amount = min(abs(reward), 0.2)
        if reward >= 0:
            logger.debug(f"[ReasoningStrategyMetaController] Reinforcing reasoner '{strategy}' by {dynamic_amount}")
            self.reinforce(strategy, amount=dynamic_amount)
        else:
            logger.debug(f"[ReasoningStrategyMetaController] Penalizing reasoner '{strategy}' by {dynamic_amount}")
            self.penalize(strategy, amount=dynamic_amount)

        if reflection_meta:
            logger.debug(f"[ReasoningStrategyMetaController] Reflection meta provided: {reflection_meta}")

            reflection_amount = 0.1
            if reflection_meta.get("success", False):
                logger.debug(f"[ReasoningStrategyMetaController] Additional reinforce from reflection meta (+{reflection_amount})")
                self.reinforce(strategy, amount=reflection_amount)
            else:
                logger.debug(f"[ReasoningStrategyMetaController] Additional penalize from reflection meta (-{reflection_amount})")
                self.penalize(strategy, amount=reflection_amount)

        self.decay_weights(decay_factor=0.99)
        logger.info(f"[ReasoningStrategyMetaController] Update complete for reasoner '{strategy}'")

    # ------------------------------------------------------------------ #
    #                       Event hooks for CognitionBase
    # ------------------------------------------------------------------ #
    def on_result(self, strategy: str, reward: float):
        """Record reward for a finished reasoning step."""
        logger.info(f"[ReasoningStrategyMetaController] on_result called for '{strategy}' with reward: {reward}")
        self.update_reward(strategy, reward)

    @staticmethod
    def compute_task_feedback_score(feedback: dict) -> float:
        """Extract a numeric score from task‑level feedback dict."""
        logger.debug(f"[ReasoningStrategyMetaController] Computing task feedback score from: {feedback}")
        cfg = load_reward_config()
        weights = cfg['reward_weights']
        coefficients = cfg['reward_coefficients']
        threshold_energy = cfg['threshold_energy']

        score = compute_structured_industrial_reward(feedback, weights, coefficients, threshold_energy)
        logger.info(f"[ReasoningStrategyMetaController] Task feedback score computed: {score:.4f}")
        return score