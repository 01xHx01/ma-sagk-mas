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

# ========== Internal Application Modules ==========
from .state_model import StateModel
from .transition_model import TransitionModel
from .correction_model import CorrectionModel
from .adapter import CognitionAdapter, MemoryAdapter
from .adapter_registry import AdapterRegistry
from .event_bus import EventBus

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
import logging
logger = logging.getLogger(__name__)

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
        self.logger = logger
        self.logger.info("[__init__] Initializing World Model components...")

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

        self.logger.info("[__init__] World Model initialization complete.")

    async def initialize(self):
        self.logger.info("[initialize] Starting WorldModel state & transition initialization.")

        try:
            current_state = self.state_model.init_from_profile()
            self.logger.info(f"[initialize] StateModel initialized with agent: {self.state_model.state.meta.get('agent_name')}")
            self.logger.info(f"[initialize] Current State of agent {self.state_model.state.meta.get('agent_name')}: {current_state}")
        except Exception as e:
            self.logger.error(f"[initialize] Failed to initialize StateModel from profile: {e}")
            raise

        try:
            system_prompt = self.state_model.profile.build_system_prompt()
            self.logger.debug(f"[initialize] Generated system prompt: {system_prompt}")
        except Exception as e:
            self.logger.error(f"[initialize] Failed to build system prompt: {e}")
            raise

        self._init_adapters(CognitionAdapter, MemoryAdapter)
        memory_adapter = self.adapter_registry.memory_adapter
        if memory_adapter and hasattr(memory_adapter, "load_from_neo4j"):
            try:
                memory_adapter.load_from_neo4j(self.transition_model)
                self.logger.info("[initialize] TransitionModel loaded from Neo4j.")
            except Exception as e:
                self.logger.error(f"[initialize] Error loading TransitionModel from Neo4j: {e}")
        else:
            self.logger.warning("[initialize] MemoryAdapter not registered or load_from_neo4j missing.")

        if self.transition_model.env_layout:
            self.logger.debug(f"[initialize] Environment layout details: {self.transition_model.env_layout}")
            self.logger.info("[initialize] Environment layout loaded.")
        else:
            self.logger.warning("[initialize] No environment layout provided.")

        self.logger.info("[initialize] WorldModel initialization completed.")

        return current_state

    # ------------------------------------------------------------------
    #                  Adapter Initialization & Management
    # ------------------------------------------------------------------
    def _init_adapters(
            self,
            memory_adapter=None,
            cognition_adapter=None,
            profile_adapter=None
    ):
        self.logger.info("[init_adapters] Initializing adapters.")
        if memory_adapter:
            self.adapter_registry.register_adapter("memory", memory_adapter)
            self.logger.debug("[init_adapters] Memory adapter registered.")
        if cognition_adapter:
            self.adapter_registry.register_adapter("cognition", cognition_adapter)
            self.logger.debug("[init_adapters] Cognition adapter registered.")
        if profile_adapter:
            self.adapter_registry.register_adapter("profile", profile_adapter)
            self.logger.debug("[init_adapters] Profile adapter registered.")
        self.logger.info("[init_adapters] All adapters initialized.")

    def dispatch_event(
            self,
            event_type: str,
            data
    ):
        self.logger.info(f"[dispatch_event] Dispatching event: {event_type}")
        self.logger.debug(f"[dispatch_event] Event data: {data}")
        self.event_bus.fire(event_type, data)

    # ------------------------------------------------------------------
    #                  State Management
    # ------------------------------------------------------------------
    async def update_state(self, perception_item):
        self.logger.info("[update_state] Updating state...")
        self.logger.debug(f"[update_state] Perception item: {perception_item}")
        try:
            new_state = self.state_model.extract_state_features(perception_item)
            self.logger.info("[update_state] State updated successfully.")
            return new_state.model_dump()
        except Exception as e:
            self.logger.error(f"[update_state] Error updating state: {e}")
            return None

    async def export_current_state(self):
        self.logger.info("[export_current_state] Exporting current state.")
        return self.state_model.export_state()

    async def reset_state(self):
        self.logger.info("[reset_state] Resetting state...")
        try:
            self.state_model.reset_internal_state()
            self.logger.info("[reset_state] State reset successfully.")
        except Exception as e:
            self.logger.error(f"[reset_state] Error resetting state: {e}")

    # ------------------------------------------------------------------
    #                  Transition & Prediction
    # ------------------------------------------------------------------
    async def predict_future(
            self,
            current_state_dict,
            action: str,
            mode="greedy"
    ):
        self.logger.info(f"[predict_future] Predicting future for action: {action}, mode: {mode}")
        self.logger.debug(f"[predict_future] Current state dict: {current_state_dict}")
        try:
            state_obj = self.state_model.state.model_validate(current_state_dict)
            predicted_state = self.transition_model.predict(state_obj, action, mode=mode)
            if predicted_state:
                self.logger.info("[predict_future] Prediction succeeded.")
                self.logger.debug(f"[predict_future] Predicted state: {predicted_state}")
                return predicted_state.model_dump()
            else:
                self.logger.warning("[predict_future] Prediction failed or no transition found.")
                return None
        except Exception as e:
            self.logger.error(f"[predict_future] Error during prediction: {e}")
            return None

    async def predict_future_with_prompt(
        self,
        current_state_dict: dict,
        prompt_embedding: list,
        max_depth: int = 2,
        min_reward: float = 0.0,
        top_k: int = 3
    ):
        self.logger.info("[predict_future_with_prompt] Predicting future with embedding prompt.")
        self.logger.debug(f"[predict_future_with_prompt] Current state: {current_state_dict}, Embedding: {prompt_embedding}")
        try:
            state_obj = self.state_model.state.model_validate(current_state_dict)
            predicted_state = self.transition_model.predict_with_structured_prompt(
                current_state=state_obj,
                prompt_embedding=prompt_embedding,
                max_depth=max_depth,
                min_reward=min_reward,
                top_k=top_k
            )
            if predicted_state:
                self.logger.info("[predict_future_with_prompt] Prediction succeeded.")
                self.logger.debug(f"[predict_future_with_prompt] Predicted state: {predicted_state}")
                return predicted_state.model_dump()
            else:
                self.logger.warning("[predict_future_with_prompt] Prediction failed or no valid candidates.")
                return None
        except Exception as e:
            self.logger.error(f"[predict_future_with_prompt] Error during prediction: {e}")
            return None

    async def query_paths_bfs(
            self,
            source_filter=None,
            action_filter=None,
            max_depth=None,
            mode="default", top_k=5
    ):
        self.logger.info("[query_paths_bfs] Querying paths (BFS)...")
        self.logger.debug(f"[query_paths_bfs] Filters - source: {source_filter}, action: {action_filter}, max_depth: {max_depth}, mode: {mode}, top_k: {top_k}")
        try:
            paths = self.transition_model.query_paths_bfs(source_state_filter=source_filter, action_filter=action_filter, max_depth=max_depth, mode=mode, top_k=top_k)
            self.logger.info("[query_paths_bfs] Paths queried successfully.")
            self.logger.debug(f"[query_paths_bfs] Resulting paths: {paths}")
            return paths
        except Exception as e:
            self.logger.error(f"[query_paths_bfs] Error querying paths: {e}")
            return []

    async def record_transition(
            self,
            source_state_dict,
            action: str,
            target_state_dict,
            probability=1.0,
            reward=0.0
    ):
        self.logger.info(f"[record_transition] Recording transition for action: {action}")
        try:
            source = self.state_model.state.model_validate(source_state_dict)
            target = self.state_model.state.model_validate(target_state_dict)
            self.transition_model.record_transition(source, action, target, probability, reward)
            self.logger.info("[record_transition] Transition recorded successfully.")
        except Exception as e:
            self.logger.error(f"[record_transition] Error recording transition: {e}")

    async def batch_record_transitions(
            self,
            transitions: list
    ):
        self.logger.info(f"[batch_record_transitions] Recording {len(transitions)} transitions.")
        parsed = []
        for idx, t in enumerate(transitions):
            self.logger.debug(f"[batch_record_transitions] Transition {idx}: {t}")
            try:
                source = self.state_model.state.model_validate(t[0])
                action = t[1]
                target = self.state_model.state.model_validate(t[2])
                prob = t[3]
                rew = t[4]
                parsed.append((source, action, target, prob, rew))
            except Exception as e:
                self.logger.error(f"[batch_record_transitions] Failed to validate transition {idx}: {e}")

        try:
            self.transition_model.record_transitions(parsed)
            self.logger.info("[batch_record_transitions] All valid transitions recorded.")
        except Exception as e:
            self.logger.error(f"[batch_record_transitions] Error recording batch transitions: {e}")

    async def validate_transition(
            self,
            source_state_dict,
            target_state_dict
    ):
        self.logger.info("[validate_transition] Validating transition...")
        try:
            source = self.state_model.state.model_validate(source_state_dict)
            target = self.state_model.state.model_validate(target_state_dict)
            result = self.transition_model.validate_transition(source, target)
            self.logger.info(f"[validate_transition] Validation result: {result}")
            return result
        except Exception as e:
            self.logger.error(f"[validate_transition] Error validating transition: {e}")
            return False

    # ------------------------------------------------------------------
    #                  Feedback & Correction
    # ------------------------------------------------------------------
    async def correct_model(
            self,
            feedback_data: dict
    ):
        self.logger.info("[correct_model] Applying correction feedback.")
        self.logger.debug(f"[correct_model] Feedback data: {feedback_data}")

        cognition_adapter = self.adapter_registry.cognition_adapter
        if cognition_adapter:
            reflection_item = feedback_data.get("memory_item")
            if reflection_item:
                self.logger.debug("[correct_model] Converting reflection to correction.")
                cognition_reflection = cognition_adapter.convert_reflection_to_correction(reflection_item, self.state_model.llm_module.llm)
                feedback_data["cognition_reflection"] = cognition_reflection
                self.logger.debug(f"[correct_model] Cognition reflection: {cognition_reflection}")

        try:
            self.correction_model.apply_feedback(
                failed_action=feedback_data.get("failed_action", ""),
                feedback_data=feedback_data.get("memory_item"),
                cognition_reflection=feedback_data.get("cognition_reflection", {})
            )
            self.logger.info("[correct_model] Correction applied successfully.")
        except Exception as e:
            self.logger.error(f"[correct_model] Error applying correction: {e}")

    # ------------------------------------------------------------------
    #                  Checkpoint & Persistence
    # ------------------------------------------------------------------
    async def save_checkpoint(
            self,
            path: str = None
    ):
        self.logger.info("[save_checkpoint] Saving checkpoint...")
        try:
            ts = self.state_model.save(path)
            self.logger.info(f"[save_checkpoint] Checkpoint saved at {ts}.")
            return ts
        except Exception as e:
            self.logger.error(f"[save_checkpoint] Error saving checkpoint: {e}")
            return None

    async def load_checkpoint(
            self,
            profile,
            llm,
            checkpoint_name: str,
            path: str = None
    ):
        self.logger.info(f"[load_checkpoint] Loading checkpoint: {checkpoint_name}")
        try:
            sm = StateModel.load(profile, llm, checkpoint_name, path=path)
            self.state_model = sm
            self.logger.info("[load_checkpoint] Checkpoint loaded successfully.")
            return sm
        except Exception as e:
            self.logger.error(f"[load_checkpoint] Error loading checkpoint: {e}")
            return None

    async def save_transition_graph(self, path: str = None):
        self.logger.info("[save_transition_graph] Saving transition graph...")
        try:
            self.transition_model.save(path)
            self.logger.info("[save_transition_graph] Transition graph saved.")
        except Exception as e:
            self.logger.error(f"[save_transition_graph] Error saving transition graph: {e}")

    async def load_transition_graph(self, path: str = None):
        self.logger.info("[load_transition_graph] Loading transition graph...")
        try:
            self.transition_model.load(path)
            self.logger.info("[load_transition_graph] Transition graph loaded.")
        except Exception as e:
            self.logger.error(f"[load_transition_graph] Error loading transition graph: {e}")

    async def visualize_transition_graph(self, path: str = None):
        self.logger.info("[visualize_transition_graph] Visualizing transition graph...")
        try:
            self.transition_model.visualize_graph(path)
            self.logger.info("[visualize_transition_graph] Visualization completed.")
        except Exception as e:
            self.logger.error(f"[visualize_transition_graph] Error visualizing graph: {e}")

    async def save_to_memory(self):
        """Persist transition graph to Neo4j via MemoryAdapter"""
        self.logger.info("[save_to_memory] Persisting TransitionModel to MemoryAdapter...")
        memory_adapter = self.adapter_registry.memory_adapter
        if memory_adapter and hasattr(memory_adapter, "save_to_neo4j"):
            try:
                memory_adapter.save_to_neo4j(self.transition_model)
                self.logger.info("[save_to_memory] TransitionModel persisted to Neo4j.")
            except Exception as e:
                self.logger.error(f"[save_to_memory] Error persisting TransitionModel: {e}")
        else:
            self.logger.warning("[save_to_memory] MemoryAdapter not registered or save_to_neo4j method missing.")

    async def load_from_memory(self):
        self.logger.info("[load_from_memory] Loading TransitionModel graph from MemoryAdapter (Neo4j)...")
        memory_adapter = self.adapter_registry.memory_adapter
        if memory_adapter and hasattr(memory_adapter, "load_from_neo4j"):
            try:
                memory_adapter.load_from_neo4j(self.transition_model)
                self.logger.info("[load_from_memory] TransitionModel graph loaded from Neo4j.")
            except Exception as e:
                self.logger.error(f"[load_from_memory] Error loading TransitionModel graph: {e}")
        else:
            self.logger.warning("[load_from_memory] MemoryAdapter not registered or load_from_neo4j method missing.")

    # ------------------------------------------------------------------
    #                  Utility Methods
    # ------------------------------------------------------------------
    def subscribe_event(
            self,
            event_type: str,
            callback
    ):
        self.logger.info(f"[subscribe_event] Subscribing to event: {event_type}")
        self.event_bus.subscribe(event_type, callback)

    def unsubscribe_event(
            self,
            event_type: str,
            callback
    ):
        self.logger.info(f"[unsubscribe_event] Unsubscribing from event: {event_type}")
        self.event_bus.unsubscribe(event_type, callback)

    def replace_state_model(self, new_state_model: StateModel):
        self.logger.info("[replace_state_model] Replacing StateModel...")
        self.state_model = new_state_model
        self.logger.info("[replace_state_model] StateModel replaced.")

    def replace_transition_model(self, new_transition_model: TransitionModel):
        self.logger.info("[replace_transition_model] Replacing TransitionModel...")
        self.transition_model = new_transition_model
        self.logger.info("[replace_transition_model] TransitionModel replaced.")

    def replace_correction_model(self, new_correction_model: CorrectionModel):
        self.logger.info("[replace_correction_model] Replacing CorrectionModel...")
        self.correction_model = new_correction_model
        self.logger.info("[replace_correction_model] CorrectionModel replaced.")

    async def close(self):
        self.logger.info("[close] Closing WorldModel and persisting state...")
        await self.save_to_memory()
        memory_adapter = self.adapter_registry.memory_adapter
        if memory_adapter and hasattr(memory_adapter, "close"):
            try:
                memory_adapter.close()
                self.logger.info("[close] MemoryAdapter closed successfully.")
            except Exception as e:
                self.logger.error(f"[close] Error closing MemoryAdapter: {e}")
        self.logger.info("[close] WorldModel closed and persisted.")