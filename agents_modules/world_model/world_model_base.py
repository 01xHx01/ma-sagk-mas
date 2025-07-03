"""
@File: world_model_base.py
@Author: 10045
@Date: 2025/6/23
@Description: WorldModelBase with LangGraph integrated graph execution.
"""
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import logging
import os

# ========== Internal Application Modules ==========
from .state_model import StateModel
from .transition_model import TransitionModel
from .correction_model import CorrectionModel
from .adapter_registry import AdapterRegistry
from .event_bus import EventBus
from config import LOG_DIR

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
def setup_world_model_logger(log_dir=LOG_DIR, log_file="world_model.log"):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("world_model_logger")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        fh = logging.FileHandler(os.path.join(log_dir, log_file), encoding="utf-8")
        formatter = logging.Formatter("[%(asctime)s][%(levelname)s][WorldModel] %(message)s")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    logger.propagate = False
    return logger

# ===================================================================
#                             CLASS: WorldModelBase
# ===================================================================
class WorldModelBase:
    def __init__(
            self,
            profile,
            llm,
            environment_layout: dict,
    ):
        self.logger = setup_world_model_logger()
        self.logger.info("Initializing World Model components...")

        self.event_bus = EventBus()
        self.state_model = StateModel(
            profile,
            llm,
            event_bus=self.event_bus
        )
        self.transition_model = TransitionModel(
            environment_layout,
            event_bus=self.event_bus
        )
        self.correction_model = CorrectionModel(
            event_bus=self.event_bus,
            transition_model=self.transition_model
        )
        self.adapter_registry = AdapterRegistry()

        self.logger.info("World Model initialization complete.")

    async def update_state(
            self,
            perception_item
    ):
        self.logger.info("Updating state...")
        new_state = self.state_model.extract_state_features(perception_item)
        self.logger.info("State updated.")
        return new_state.model_dump()

    async def predict_future(
            self,
            current_state_dict,
            action: str
    ):
        self.logger.info(f"Predicting future state for action: {action}")
        state_obj = self.state_model.state.model_validate(current_state_dict)
        predicted_state = self.transition_model.predict(state_obj, action, mode="greedy")
        if predicted_state:
            self.logger.info("Prediction succeeded.")
            return predicted_state.model_dump()
        else:
            self.logger.warning("Prediction failed or no transition found.")
            return None

    async def correct_model(
            self,
            feedback_data: dict
    ):
        self.logger.info("Applying correction feedback...")
        self.correction_model.apply_feedback(
            failed_action=feedback_data.get("failed_action", ""),
            feedback_data=feedback_data.get("memory_item"),
            cognition_reflection=feedback_data.get("cognition_reflection", {})
        )
        self.logger.info("Correction applied.")

    async def save_checkpoint(
            self,
            path: str = None
    ):
        self.logger.info("Saving checkpoint...")
        ts = self.state_model.save(path)
        self.logger.info(f"Checkpoint saved at {ts}.")
        return ts

    async def load_checkpoint(
            self,
            profile,
            llm,
            checkpoint_name: str,
            path: str = None
    ):
        self.logger.info(f"Loading checkpoint: {checkpoint_name}")
        sm = StateModel.load(profile, llm, checkpoint_name, path=path)
        self.state_model = sm
        self.logger.info("Checkpoint loaded.")
        return sm

    async def export_current_state(self):
        self.logger.info("Exporting current state...")
        return self.state_model.export_state()

    async def reset_state(self):
        self.logger.info("Resetting state...")
        self.state_model.reset_internal_state()
        self.logger.info("State reset.")

    async def record_transition(
            self,
            source_state_dict,
            action: str,
            target_state_dict,
            probability=1.0,
            reward=0.0
    ):
        self.logger.info(f"Recording transition for action: {action}")
        source = self.state_model.state.model_validate(source_state_dict)
        target = self.state_model.state.model_validate(target_state_dict)
        self.transition_model.record_transition(source, action, target, probability, reward)
        self.logger.info("Transition recorded.")

    async def batch_record_transitions(
            self,
            transitions: list
    ):
        self.logger.info("Batch recording transitions...")
        parsed = []
        for t in transitions:
            source = self.state_model.state.model_validate(t[0])
            action = t[1]
            target = self.state_model.state.model_validate(t[2])
            prob = t[3]
            rew = t[4]
            parsed.append((source, action, target, prob, rew))
        self.transition_model.record_transitions(parsed)
        self.logger.info("Batch transitions recorded.")

    async def query_paths_bfs(
            self,
            source_filter=None,
            action_filter=None,
            max_depth=None,
            mode="default", top_k=5
    ):
        self.logger.info("Querying paths (BFS)...")
        paths = self.transition_model.query_paths_bfs(
            source_state_filter=source_filter,
            action_filter=action_filter,
            max_depth=max_depth,
            mode=mode,
            top_k=top_k
        )
        self.logger.info("Paths queried.")
        return paths

    async def validate_transition(
            self,
            source_state_dict,
            target_state_dict
    ):
        self.logger.info("Validating transition...")
        source = self.state_model.state.model_validate(source_state_dict)
        target = self.state_model.state.model_validate(target_state_dict)
        result = self.transition_model.validate_transition(source, target)
        self.logger.info(f"Transition validation result: {result}")
        return result

    async def save_transition_graph(
            self,
            path: str = None
    ):
        self.logger.info("Saving transition graph...")
        self.transition_model.save(path)
        self.logger.info("Transition graph saved.")

    async def load_transition_graph(
            self,
            path: str = None
    ):
        self.logger.info("Loading transition graph...")
        self.transition_model.load(path)
        self.logger.info("Transition graph loaded.")

    async def visualize_transition_graph(
            self,
            path: str = None
    ):
        self.logger.info("Visualizing transition graph...")
        self.transition_model.visualize_graph(path)
        self.logger.info("Transition graph visualization completed.")

    def subscribe_event(
            self,
            event_type: str,
            callback
    ):
        self.logger.info(f"Subscribing to event: {event_type}")
        self.event_bus.subscribe(event_type, callback)

    def unsubscribe_event(
            self,
            event_type: str,
            callback
    ):
        self.logger.info(f"Unsubscribing from event: {event_type}")
        self.event_bus.unsubscribe(event_type, callback)