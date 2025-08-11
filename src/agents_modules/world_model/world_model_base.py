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
from typing import Optional, Tuple, List, Dict

# ========== Internal Application Modules ==========
from .state_model import StateModel,  StateSchema, TaskContext
from .transition_model import TransitionModel
from .correction_model import CorrectionModel
from .adapter import CognitionAdapter, MemoryAdapter
from .adapter_registry import AdapterRegistry
from .event_bus import EventBus
from src.schemas.memory_item import MemoryItem
from src.agents_modules.profiling import Profile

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
            llm_transition_extraction: bool = False,
            namespace: str = ""
    ):
        self.ns = namespace.lower().strip() + "_" if namespace else ""
        self.logger = logger
        self.logger.info("[WorldModelBase.__init__] Initializing World Model components...")
        self.profile: Profile = profile or Profile.default()
        self.llm = llm
        self.event_bus = EventBus()
        self.state_model = StateModel(
            self.profile,
            llm,
            event_bus=self.event_bus
        )
        self.transition_model = TransitionModel(
            environment_layout,
            event_bus=self.event_bus,
            namespace=self.ns,
        )
        self.llm_transition_extraction = llm_transition_extraction
        self.correction_model = CorrectionModel(
            event_bus=self.event_bus,
            transition_model=self.transition_model
        )
        self.adapter_registry = AdapterRegistry()

        self._decay_interval = 100
        self._decay_counter = 0

        self.logger.info("[WorldModelBase.__init__] World Model initialization complete.")

    def _pref(self, raw: str) -> str:
        return f"{self.ns}{raw}"

    def initialize(self):
        """Initialize the world model components:

        - Bind models
        - Initialize state
        - Build system prompt
        - Initialize adapters
        - Load memory (Neo4j)
        - Load static transitions
        """
        self.logger.info("[WorldModelBase.initialize] 🚀 Initialization started.")

        # 1️⃣ Bind TransitionModel to StateModel
        self.logger.debug("[WorldModelBase.initialize] Binding TransitionModel to StateModel.")
        self.state_model.bind_transition_model(self.transition_model)

        # 2️⃣ Bootstrap current state from profile
        try:
            current_state = self.state_model.init_from_profile()
            agent_name = self.state_model.state.meta.get("agent_name")
            self.logger.info(
                "[WorldModelBase.initialize] State initialized for '%s': %s", agent_name, current_state
            )
        except Exception as e:
            self.logger.exception("[WorldModelBase.initialize] Failed to initialize state from profile.")
            raise

        # 3️⃣ Build system prompt
        try:
            prompt = self.state_model.profile.build_system_prompt()
            self.logger.debug("[WorldModelBase.initialize] System prompt built: %s", prompt)
        except Exception:
            self.logger.exception("[WorldModelBase.initialize] Failed to build system prompt.")

        # 4️⃣ Initialize adapters
        self._init_adapters(
            memory_adapter=MemoryAdapter,
            cognition_adapter=CognitionAdapter
        )

        # 5️⃣ Load memory from Neo4j (if available)
        mem = self.adapter_registry.memory_adapter
        if mem and hasattr(mem, "load_from_neo4j"):
            try:
                mem.load_from_neo4j(self.transition_model)
                self.logger.info("[WorldModelBase.initialize] Graph successfully loaded from Neo4j.")
            except Exception:
                self.logger.exception("[WorldModelBase.initialize] Failed to load graph from Neo4j.")

        # 6️⃣ Initialize static transitions from environment layout
        base_state_template = StateSchema(
            meta=self.state_model.state.meta,
            task_context=TaskContext(
                location="initialized",
                task_status=None,
                current_action=None,
            )
        )
        if self.llm_transition_extraction:
            self.transition_model.initialize_llm_transitions(
                raw_layout=self.transition_model.env_layout,
                llm=self.llm,
                full_mode=False,
            )
        else:
            if self.transition_model.env_layout:
                try:
                    self.transition_model.initialize_static_transitions(
                        layout=self.transition_model.env_layout,
                        base_state_template=base_state_template,
                        full_mode=False,
                    )
                    self.logger.info("[WorldModelBase.initialize] Static transitions initialized from environment layout.")
                except Exception:
                    self.logger.exception("[WorldModelBase.initialize] Failed to initialize static transitions.")
            else:
                self.logger.warning(
                    "[WorldModelBase.initialize] No environment layout provided. Skipping static transitions.")

        self.logger.info("[WorldModelBase.initialize] ✅ Initialization completed.")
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
        """Instantiate and register optional adapters."""
        self.logger.info("[WorldModelBase.init_adapters] 🔌 Initializing adapters...")

        if memory_adapter:
            mem_instance = memory_adapter(event_bus=self.event_bus)
            self.adapter_registry.register_adapter("memory", mem_instance)
            self.logger.debug("[WorldModelBase.init_adapters] Memory adapter registered.")

        if cognition_adapter:
            cog_instance = cognition_adapter(world_model=self)
            self.adapter_registry.register_adapter("cognition", cog_instance)
            self.logger.debug("[WorldModelBase.init_adapters] Cognition adapter registered.")

        if profile_adapter:
            self.adapter_registry.register_adapter("profile", profile_adapter)
            self.logger.debug("[WorldModelBase.init_adapters] Profile adapter registered.")

        self.logger.info("[WorldModelBase.init_adapters] ✅ All adapters ready.")

    def dispatch_event(
            self,
            event_type: str,
            data
    ):
        """Fire an event via the internal event bus."""
        self.logger.info("[WorldModelBase.dispatch_event] Dispatching event: %s", event_type)
        self.logger.debug("[WorldModelBase.dispatch_event] Event data: %s", data)
        self.event_bus.fire(event_type, data)

    # ------------------------------------------------------------------
    #                  Facade
    # ------------------------------------------------------------------
    async def state_io(
            self,
            *,
            perception_item: Optional[MemoryItem] = None,
            as_memory_item: bool = False,
            reset: bool = False,
            full_mode: bool = False,
    ):
        """
        Unified state read / write.

        Args
        ----
        perception_item : MemoryItem, optional
            When provided → call `update_state()` to merge perception.
        as_memory_item : bool, default False
            When True → return MemoryItem, else dict.
        reset : bool, default False
            Force reset the internal state before export.
        full_mode : bool, default False
            Control whether to use full mode.

        Returns
        -------
        dict | MemoryItem | None
        """
        self.logger.info("[state_io] ⚙️ State IO invoked. reset=%s, as_memory_item=%s, perception_item=%s",
                         reset, as_memory_item, "provided" if perception_item else "not provided")

        # 🔄 Reset state if requested
        if reset:
            self.logger.debug("[state_io] Resetting internal state...")
            await self.reset_state()
            self.logger.info("[state_io] ✅ State has been reset.")

        # 👁️ Update state with a new perception
        if perception_item is not None:
            self.logger.debug("[state_io] Updating state with new perception item...")
            await self.update_state(perception_item, full_mode = full_mode)
            self.logger.info("[state_io] 🧠 State successfully updated from perception.")

        # 📤 Export the current state
        self.logger.debug("[state_io] Exporting current state (as_memory_item=%s)...", as_memory_item)
        result = await self.export_current_state(memory_item=as_memory_item)

        self.logger.info("[state_io] ✅ State export completed.")
        return result

    async def update_transitions(
            self,
            *,
            single: Optional[Tuple[dict, str, dict, float, float]] = None,
            batch: Optional[List[Tuple[dict, str, dict, float, float]]] = None,
            adjust_edge: Optional[Tuple[dict, dict, Dict[str, float]]] = None,
            disable: Optional[Tuple[dict, dict]] = None,
            decay: bool = False,
            full_mode: bool = False,
    ):
        """
        Unified handler for transition graph updates.

        Parameters
        ----------
        single: (src: dict, action: str, dst: dict, probability: float, reward: float), optional
            Add a single transition record.
        batch : list of (src, action, dst, probability, reward), optional
            Add multiple transitions at once.
        adjust_edge: (src: dict, dst: dict, update: {"probability": float, "reward": float}), optional
            Adjust edge weight or reward between two states.
        disable: (src: dict, dst: dict), optional
            Disable an existing transition edge.
        decay : bool
            If True, trigger non-blocking decay of graph.
        full_mode : bool
            If True, export full state representation.
        """
        self.logger.info("[update_transitions] ⚙️ Updating transition graph...")

        # 🔹 Single transition
        if single:
            src, action, dst, prob, reward = single
            self.logger.debug("[update_transitions] Recording single transition: %s --[%s]-> %s (p=%.2f, r=%.2f)",
                              src.get("id", "src"), action, dst.get("id", "dst"), prob, reward)
            await self.record_transition(src, action, dst, prob, reward, full_mode)
            self.logger.info("[update_transitions] ✅ Single transition recorded.")

        # 🔹 Batch transitions
        if batch:
            self.logger.debug("[update_transitions] Recording batch of %d transitions...", len(batch))
            await self.batch_record_transitions(batch, full_mode)
            self.logger.info("[update_transitions] ✅ Batch transitions recorded.")

        # 🔹 Adjust edge weights or rewards
        if adjust_edge:
            src, dst, update = adjust_edge
            self.logger.debug("[update_transitions] Adjusting edge from %s to %s with update: %s",
                              src.get("id", "src"), dst.get("id", "dst"), update)
            await self.update_edge(
                src, dst,
                probability=update.get("probability"),
                reward=update.get("reward"),
                full_mode = full_mode,
            )
            self.logger.info("[update_transitions] ✅ Edge adjusted.")

        # 🔹 Disable edge
        if disable:
            src, dst = disable
            self.logger.debug("[update_transitions] Disabling edge from %s to %s...",
                              src.get("id", "src"), dst.get("id", "dst"))
            self.disable_edge(src, dst, full_mode=full_mode)
            self.logger.info("[update_transitions] ✅ Edge disabled.")

        # 🔹 Trigger graph decay (non-blocking)
        if decay:
            self.logger.debug("[update_transitions] Triggering transition graph decay...")
            self._maybe_decay()
            self.logger.info("[update_transitions] ✅ Decay triggered.")

        self.logger.info("[update_transitions] ✅ Transition update completed.")

    async def query_transitions(
            self,
            *,
            current_state: dict | None = None,
            actions: list[str] | None = None,
            goal_query: str | None = None,
            path_depth: int = 1,
            mode: str = "auto",
            top_k: int = 3,
            full_mode: bool = False,
    ):
        """
        Unified interface for querying state transitions using various strategies.

        Parameters
        ----------
        current_state : dict | None
            The current state. If None, exports from an internal state.
        actions : list[str] | None
            Explicit actions for simulation.
        goal_query : str | None
            Natural language goal description.
        path_depth : int
            Depth of planning. 1 for single-step, >1 for multistep pathfinding.
        mode : str
            Strategy: "auto", "greedy", "sampling", "probability", "shortest".
        top_k : int
            Number of top results to return.
        full_mode : bool
            Whether to return full state representation.

        Returns
        -------
        dict | list | None
            Depends on strategy:
                - {'action': StateSchema, ...}
                - StateSchema
                - List[List[TransitionRecord]]
                - List[dict{score,…}]
        """
        self.logger.info("[query_transitions] 🔍 Query started. path_depth=%d, mode=%s, top_k=%d", path_depth, mode,
                         top_k)
        self.logger.debug("[query_transitions] Input args: actions=%s | goal_query=%s | full_mode=%s",
                          actions, goal_query, full_mode)

        # Export current state if not explicitly passed
        state_dict = current_state or await self.export_current_state()
        if not state_dict:
            self.logger.warning("[query_transitions] ❌ No current state available.")
            return None

        # ---------- 🧭 Strategy: Single-step with explicit actions ----------
        if actions and path_depth == 1:
            mode = "greedy" if mode == "auto" else mode
            self.logger.info("[query_transitions] ➤ Single-step prediction with actions (%s) using mode '%s'", actions,
                             mode)

            results = {}
            for action in actions:
                self.logger.debug("[query_transitions] Predicting future state for action: %s", action)
                future_state = self.predict_future(state_dict, action, mode=mode, full_mode=full_mode)

                if future_state:
                    results[action] = future_state
                    self.logger.debug("[query_transitions] ✅ Prediction succeeded for action: %s", action)
                else:
                    self.logger.debug("[query_transitions] ⚠️ No result for action: %s", action)

            return results or None

        # ---------- 🧠 Strategy: Single-step with semantic query ----------
        if goal_query and path_depth == 1:
            self.logger.info("[query_transitions] ➤ Semantic single-step prediction for goal: '%s'", goal_query)
            embedding = self.transition_model.embed_text(goal_query)
            return self.predict_future_with_prompt(
                state_dict,
                embedding,
                top_k=top_k,
                full_mode=full_mode,
            )

        # ---------- 🔁 Strategy: Multi-step path planning ----------
        if path_depth > 1:
            mode = "probability" if mode == "auto" else mode
            self.logger.info("[query_transitions] ➤ Multi-step path planning (depth=%d, mode=%s)", path_depth, mode)

            minimal_state = {
                "meta": {"agent_name": state_dict["meta"]["agent_name"]},
                "task_context": {
                    "location": state_dict["task_context"]["location"],
                }
            }
            source_filter = lambda s: s == self._validate_state_dict(minimal_state)
            action_filter = actions if actions and len(actions) > 1 else (actions[0] if actions else None)

            return await self.query_paths_bfs(
                source_filter=source_filter,
                action_filter=action_filter,
                max_depth=path_depth,
                mode=mode,
                top_k=top_k,
                full_mode=full_mode,
            )

        # ---------- 🧾 Strategy: Pure semantic retrieval ----------
        if goal_query:
            self.logger.info("[query_transitions] ➤ Semantic retrieval for goal: '%s'", goal_query)
            return self.query_by_semantics(goal_query, top_k=top_k)

        # ---------- ❌ Fallback: Invalid argument combination ----------
        self.logger.error("[query_transitions] ❌ Invalid combination of parameters.")
        raise ValueError("Invalid combination of arguments for query_transitions()")

    async def snapshot(
            self,
            *,
            op: str,
            checkpoint: Optional[str] = None,
            path: Optional[str] = None,
            profile=None,
            llm=None,
    ):
        """
        Unified persistence utility for model state, memory, and transition graph.

        Parameters
        ----------
        op : str
            Operation to perform. One of:
                - "save": Save model checkpoint
                - "load": Load model checkpoint
                - "save_graph": Save transition graph to file
                - "load_graph": Load transition graph from file
                - "save_mem": Save memory adapter state
                - "load_mem": Load memory adapter state
        checkpoint : str, optional
            Checkpoint name for save/load (used in "load").
        path : str, optional
            File path for graph save/load operations.
        profile : optional
            Profile object used when loading checkpoint.
        llm : optional
            Language model object passed to load_checkpoint (if needed).
        """
        self.logger.info("[snapshot] 📦 Starting snapshot operation: '%s'", op)

        match op:
            case "save":
                self.logger.debug("[snapshot] Saving model checkpoint...")
                self.save_checkpoint()
                self.logger.info("[snapshot] ✅ Model checkpoint saved.")

            case "load":
                self.logger.debug("[snapshot] Loading model checkpoint (checkpoint=%s)...", checkpoint)
                self.load_checkpoint(profile=profile, llm=llm, checkpoint_name=checkpoint)
                self.logger.info("[snapshot] ✅ Model checkpoint loaded.")

            case "save_graph":
                if not path:
                    self.logger.error("[snapshot] ❌ Path is required for 'save_graph'.")
                    raise ValueError("Path is required for 'save_graph'")
                self.logger.debug("[snapshot] Saving transition graph to path: %s", path)
                self.save_transition_graph(path)
                self.logger.info("[snapshot] ✅ Transition graph saved.")

            case "load_graph":
                if not path:
                    self.logger.error("[snapshot] ❌ Path is required for 'load_graph'.")
                    raise ValueError("Path is required for 'load_graph'")
                self.logger.debug("[snapshot] Loading transition graph from path: %s", path)
                self.load_transition_graph(path)
                self.logger.info("[snapshot] ✅ Transition graph loaded.")

            case "save_mem":
                self.logger.debug("[snapshot] Saving memory adapter...")
                await self.save_to_memory()
                self.logger.info("[snapshot] ✅ Memory saved.")

            case "load_mem":
                self.logger.debug("[snapshot] Loading memory adapter...")
                await self.load_from_memory()
                self.logger.info("[snapshot] ✅ Memory loaded.")

            case _:
                self.logger.error("[snapshot] ❌ Unsupported snapshot operation: '%s'", op)
                raise ValueError(f"Unsupported snapshot operation: '{op}'")

    # ------------------------------------------------------------------
    #                  State Management
    # ------------------------------------------------------------------
    async def update_state(self, perception_item, full_mode=False):
        self.logger.info("[WorldModelBase.update_state] Updating state...")
        self.logger.debug(f"[WorldModelBase.update_state] Perception item: {perception_item}")
        try:
            new_state = self.state_model.extract_state_features(perception_item, full_mode=full_mode)
            self.logger.debug(f"[WorldModelBase.update_state] New state extracted: {new_state}")
            self.logger.info("[WorldModelBase.update_state] State updated successfully.")
            return new_state.model_dump()
        except Exception as e:
            self.logger.error(f"[WorldModelBase.update_state] Error updating state: {e}")
            return None

    async def export_current_state(self, memory_item=None):
        if memory_item:
            self.logger.info("[WorldModelBase.export_current_state] Exporting current state as MemoryItem.")
            return self.state_model.export_as_memory_item()
        else:
            self.logger.info("[WorldModelBase.export_current_state] Exporting current state as dict.")
            return self.state_model.export_state()

    def get_symbolic_graph(self) -> dict:
        return self.state_model.export_symbolic_graph()

    def visualize_symbolic_graph(self, path: str | None = None):
        self.state_model.visualize_symbolic_graph(path)

    def export_state_json(self) -> str:
        return self.state_model.to_json()

    async def reset_state(self):
        self.logger.info("[WorldModelBase.reset_state] Resetting state...")
        try:
            self.state_model.reset_internal_state()
            self.logger.info("[WorldModelBase.reset_state] State reset successfully.")
        except Exception as e:
            self.logger.error(f"[WorldModelBase.reset_state] Error resetting state: {e}")

    def replace_state_model(self, new_state_model: StateModel):
        self.logger.info("[WorldModelBase.replace_state_model] Replacing StateModel...")
        self.state_model = new_state_model
        self.logger.info("[WorldModelBase.replace_state_model] StateModel replaced.")

    # ------------------------------------------------------------------
    #                  Transition
    # ------------------------------------------------------------------
    async def record_transition(
        self,
        source_state_dict: dict,
        action: str,
        target_state_dict: dict,
        probability: float = 1.0,
        reward: float = 0.0,
        full_mode: bool = False,
    ):
        """Record a single transition in the transition graph."""
        try:
            src = self._validate_state_dict(source_state_dict)
            dst = self._validate_state_dict(target_state_dict)
            self.transition_model.record_transition(
                source_state=src,
                action=action,
                target_state=dst,
                probability=probability,
                reward=reward,
                full_mode=full_mode,
            )

            self._maybe_decay()
        except Exception:
            self.logger.exception("[WorldModelBase.record_transition] failed")

    async def batch_record_transitions(
        self,
        transitions: list[tuple[dict, str, dict, float, float]],
        full_mode: bool = False,
    ):
        """ Record a batch of transitions in the transition graph. """
        parsed = []
        for idx, (s_dict, act, t_dict, prob, rew) in enumerate(transitions):
            try:
                parsed.append((
                    self._validate_state_dict(s_dict),
                    act,
                    self._validate_state_dict(t_dict),
                    prob,
                    rew,
                ))
            except Exception as e:
                self.logger.error(f"[batch_record_transitions] skip idx={idx}: {e}")

        if parsed:
            try:
                self.transition_model.record_transitions(parsed, full_mode=full_mode)
                self._maybe_decay()
            except Exception:
                self.logger.exception("[batch_record_transitions] failed")

    def validate_transition(
        self,
        source_state_dict: dict,
        target_state_dict: dict,
    ) -> bool:
        """ validate a transition in the transition graph. """
        try:
            src = self._validate_state_dict(source_state_dict)
            dst = self._validate_state_dict(target_state_dict)
            return self.transition_model.validate_transition(src, dst)
        except Exception:
            self.logger.exception("[WorldModelBase.validate_transition] failed")
            return False

    def export_transition_dataset(self, path: str, fmt: str = "parquet"):
        self.transition_model.export_dataset(path, fmt=fmt)

    def replace_transition_model(self, new_transition_model: TransitionModel):
        self.logger.info("[WorldModelBase.replace_transition_model] Replacing TransitionModel...")
        self.transition_model = new_transition_model
        self.logger.info("[WorldModelBase.replace_transition_model] TransitionModel replaced.")

    async def update_edge(
        self,
        source_state_dict: dict,
        target_state_dict: dict,
        *,
        probability: float | None = None,
        reward: float | None = None,
        full_mode=False
    ):
        src = self._validate_state_dict(source_state_dict)
        dst = self._validate_state_dict(target_state_dict)
        if probability is not None:
            self.transition_model.update_edge_probability(src, dst, probability, full_mode = full_mode)
        if reward is not None:
            self.transition_model.update_edge_reward(src, dst, reward, full_mode = full_mode)

    def disable_edge(self, source_state_dict: dict, target_state_dict: dict, full_mode=False):
        self.transition_model.disable_edge(
            self._validate_state_dict(source_state_dict),
            self._validate_state_dict(target_state_dict),
            full_mode=full_mode,
        )

    def disable_edge_ids(self, edge_ids: list[tuple[str, str]]):
        self.transition_model.disable_edge_ids(edge_ids)

    def _maybe_decay(self):
        self._decay_counter += 1
        if self._decay_counter >= self._decay_interval:
            self._decay_counter = 0
            self.decay_edge_probabilities(half_life_h=24.0)

        self.logger.debug(
            "[WorldModelBase] decay_counter=%d/%d",
            self._decay_counter, self._decay_interval
        )

    def decay_edge_probabilities(self, half_life_h: float = 24.0):
        self.transition_model.decay_probabilities(half_life_h=half_life_h)

    def detect_degraded_edges(self, prob_thr: float = 0.2, min_uses: int = 3):
        return self.transition_model.detect_degraded_edges(
            prob_thr=prob_thr, min_uses=min_uses
        )

    # ------------------------------------------------------------------
    #                  Prediction
    # ------------------------------------------------------------------
    def predict_future(
        self,
        current_state_dict: dict,
        action: str,
        mode: str = "greedy",
        full_mode: bool = False,
    ):
        """Single-step state prediction."""
        self.logger.info(f"[WorldModelBase.predict_future] action={action}, mode={mode}")
        try:
            state_obj = self._validate_state_dict(current_state_dict)
            return self.transition_model.predict(
                current_state=state_obj,
                action=action,
                mode=mode,
                full_mode=full_mode,
            )
        except Exception:
            self.logger.exception("[WorldModelBase.predict_future] failed")
            return None

    def predict_future_with_prompt(
        self,
        current_state_dict: dict,
        prompt_embedding: list,
        max_depth: int = 2,
        min_reward: float = 0.0,
        top_k: int = 3,
        full_mode: bool = False,
    ):
        """ Prediction with structured prompt."""
        self.logger.info("[WorldModelBase.predict_future_with_prompt] start")
        try:
            state_obj = self._validate_state_dict(current_state_dict)
            return self.transition_model.predict_with_structured_prompt(
                current_state=state_obj,
                prompt_embedding=prompt_embedding,
                max_depth=max_depth,
                min_reward=min_reward,
                top_k=top_k,
                full_mode=full_mode,
            )
        except Exception:
            self.logger.exception("[WorldModelBase.predict_future_with_prompt] failed")
            return []

    def query_by_semantics(self, query: str, top_k: int = 5):
        """Query the transition graph by semantics."""
        return self.transition_model.query_by_semantics(query, top_k=top_k)

    async def query_paths_bfs(
            self,
            source_filter=None,
            action_filter=None,
            max_depth=None,
            mode="default", top_k=5,
            full_mode = False,
    ):
        self.logger.info("[WorldModelBase.query_paths_bfs] Querying paths (BFS)...")
        self.logger.debug(f"[WorldModelBase.query_paths_bfs] Filters - source: {source_filter}, action: {action_filter}, max_depth: {max_depth}, mode: {mode}, top_k: {top_k}")
        try:
            paths = self.transition_model.query_paths_bfs(source_state_filter=source_filter, action_filter=action_filter, max_depth=max_depth, mode=mode, top_k=top_k, full_mode=full_mode)
            self.logger.info("[WorldModelBase.query_paths_bfs] Paths queried successfully.")
            self.logger.debug(f"[WorldModelBase.query_paths_bfs] Resulting paths: {paths}")
            return paths
        except Exception as e:
            self.logger.error(f"[WorldModelBase.query_paths_bfs] Error querying paths: {e}")
            return []

    # ------------------------------------------------------------------
    #                  Feedback & Correction
    # ------------------------------------------------------------------
    async def correct_model(
            self,
            feedback_data: dict,
            full_mode: bool = False,
    ):
        self.logger.info("[WorldModelBase.correct_model] Applying correction feedback.")
        self.logger.debug(f"[WorldModelBase.correct_model] Feedback data: {feedback_data}")

        cognition_adapter = self.adapter_registry.cognition_adapter
        if cognition_adapter:
            reflection_item = feedback_data
            if reflection_item:
                self.logger.debug("[WorldModelBase.correct_model] Converting reflection to correction.")
                cognition_reflection = cognition_adapter.convert_reflection_to_correction(
                    reflection_item,
                    self.state_model.llm_module.llm
                )
                feedback_data["cognition_reflection"] = cognition_reflection
                self.logger.debug(f"[WorldModelBase.correct_model] Cognition reflection: {cognition_reflection}")

        try:
            self.correction_model.apply_feedback(
                failed_action=feedback_data.get("failed_action", ""),
                feedback_data=feedback_data.get("memory_item"),
                cognition_reflection=feedback_data.get("cognition_reflection", {}),
                full_mode=full_mode,
            )
            self.logger.info("[WorldModelBase.correct_model] Correction applied successfully.")
        except Exception as e:
            self.logger.error(f"[WorldModelBase.correct_model] Error applying correction: {e}")

    def replace_correction_model(self, new_correction_model: CorrectionModel):
        self.logger.info("[WorldModelBase.replace_correction_model] Replacing CorrectionModel...")
        self.correction_model = new_correction_model
        self.logger.info("[WorldModelBase.replace_correction_model] CorrectionModel replaced.")

    # ------------------------------------------------------------------
    #                  Checkpoint & Persistence
    # ------------------------------------------------------------------
    def save_checkpoint(
            self,
            path: str = None
    ):
        self.logger.info("[WorldModelBase.save_checkpoint] Saving checkpoint...")
        try:
            ts = self.state_model.save(path)
            self.logger.info(f"[WorldModelBase.save_checkpoint] Checkpoint saved at {ts}.")
            return ts
        except Exception as e:
            self.logger.error(f"[WorldModelBase.save_checkpoint] Error saving checkpoint: {e}")
            return None

    def load_checkpoint(
            self,
            profile,
            llm,
            checkpoint_name: str,
            path: str = None
    ):
        self.logger.info(f"[WorldModelBase.load_checkpoint] Loading checkpoint: {checkpoint_name}")
        try:
            sm = StateModel.load(profile, llm, checkpoint_name, path=path)
            self.state_model = sm
            self.logger.info("[WorldModelBase.load_checkpoint] Checkpoint loaded successfully.")
            return sm
        except Exception as e:
            self.logger.error(f"[WorldModelBase.load_checkpoint] Error loading checkpoint: {e}")
            return None

    def save_transition_graph(self, path: str = None):
        self.logger.info("[WorldModelBase.save_transition_graph] Saving transition graph...")
        try:
            self.transition_model.save(path)
            self.logger.info("[WorldModelBase.save_transition_graph] Transition graph saved.")
        except Exception as e:
            self.logger.error(f"[WorldModelBase.save_transition_graph] Error saving transition graph: {e}")

    def load_transition_graph(self, path: str = None):
        self.logger.info("[WorldModelBase.load_transition_graph] Loading transition graph...")
        try:
            self.transition_model.load(path)
            self.logger.info("[WorldModelBase.load_transition_graph] Transition graph loaded.")
        except Exception as e:
            self.logger.error(f"[WorldModelBase.load_transition_graph] Error loading transition graph: {e}")

    def visualize_transition_graph(self, path: str = None):
        self.logger.info("[WorldModelBase.visualize_transition_graph] Visualizing transition graph...")
        try:
            self.transition_model.visualize_graph(path)
            self.logger.info("[WorldModelBase.visualize_transition_graph] Visualization completed.")
        except Exception as e:
            self.logger.error(f"[WorldModelBase.visualize_transition_graph] Error visualizing graph: {e}")

    async def save_to_memory(self):
        """Persist transition graph to Neo4j via MemoryAdapter"""
        self.logger.info("[WorldModelBase.save_to_memory] Persisting TransitionModel to MemoryAdapter...")
        memory_adapter = self.adapter_registry.memory_adapter
        if memory_adapter and hasattr(memory_adapter, "save_to_neo4j"):
            try:
                memory_adapter.save_to_neo4j(self.transition_model)
                self.logger.info("[WorldModelBase.save_to_memory] TransitionModel persisted to Neo4j.")
            except Exception as e:
                self.logger.error(f"[WorldModelBase.save_to_memory] Error persisting TransitionModel: {e}")
        else:
            self.logger.warning("[WorldModelBase.save_to_memory] MemoryAdapter not registered or save_to_neo4j method missing.")

    async def load_from_memory(self):
        self.logger.info("[WorldModelBase.load_from_memory] Loading TransitionModel graph from MemoryAdapter (Neo4j)...")
        memory_adapter = self.adapter_registry.memory_adapter
        if memory_adapter and hasattr(memory_adapter, "load_from_neo4j"):
            try:
                memory_adapter.load_from_neo4j(self.transition_model)
                self.logger.info("[WorldModelBase.load_from_memory] TransitionModel graph loaded from Neo4j.")
            except Exception as e:
                self.logger.error(f"[WorldModelBase.load_from_memory] Error loading TransitionModel graph: {e}")
        else:
            self.logger.warning("[WorldModelBase.load_from_memory] MemoryAdapter not registered or load_from_neo4j method missing.")

    # ------------------------------------------------------------------
    #                  Utility Methods
    # ------------------------------------------------------------------
    def subscribe_event(
            self,
            event_type: str,
            callback
    ):
        self.logger.info(f"[WorldModelBase.subscribe_event] Subscribing to event: {event_type}")
        self.event_bus.subscribe(event_type, callback)

    def unsubscribe_event(
            self,
            event_type: str,
            callback
    ):
        self.logger.info(f"[WorldModelBase.unsubscribe_event] Unsubscribing from event: {event_type}")
        self.event_bus.unsubscribe(event_type, callback)

    async def close(self):
        self.logger.info("[WorldModelBase.close] Closing WorldModel and persisting state...")
        await self.save_to_memory()
        memory_adapter = self.adapter_registry.memory_adapter
        if memory_adapter and hasattr(memory_adapter, "close"):
            try:
                memory_adapter.close()
                self.logger.info("[WorldModelBase.close] MemoryAdapter closed successfully.")
            except Exception as e:
                self.logger.error(f"[WorldModelBase.close] Error closing MemoryAdapter: {e}")
        self.logger.info("[WorldModelBase.close] WorldModel closed and persisted.")

    @staticmethod
    def _validate_state_dict(state_dict: dict) -> "StateSchema":
        """Convert a raw *state_dict* into a **StateSchema** instance."""
        return StateSchema.model_validate(state_dict)