
# ===================================================================
#                             CLASS: WorldModelBase
# ===================================================================
class WorldModelBase:
    def __init__(
            self,
            state_model,
            transition_model,
            correction_model
    ):
        self.state_model = state_model
        self.transition_model = transition_model
        self.correction_model = correction_model

    def update_state(
            self,
            perception_output: dict
    ) -> dict:
        return self.state_model.extract_state_features(perception_output)

    def update_transition(
            self,
            source_state: dict,
            action: str,
            target_state: dict,
            reward: float = 1.0,
            probability: float = 1.0
    ) -> None:
        self.transition_model.record_transition(source_state,
                                                action,
                                                target_state,
                                                reward,
                                                probability)

    def apply_feedback(
            self,
            failed_action: str,
            feedback_data: dict,
            reflection_meta: dict = None
    ) -> None:
        self.correction_model.apply_feedback(failed_action,
                                             feedback_data,
                                             reflection_meta)

    def replay_paths(
            self,
            source_state: dict,
            depth: int = 3
    ) -> list:
        if hasattr(self.transition_model, 'query_paths'):
            return self.transition_model.query_paths(source_state, depth)
        return []

    def predict_path(
            self,
            current_state: dict,
            planned_action: str,
            horizon: int = 3
    ) -> list:
        if hasattr(self.transition_model, 'predict_future_path'):
            return self.transition_model.predict_future_path(current_state, planned_action, horizon)
        return []
