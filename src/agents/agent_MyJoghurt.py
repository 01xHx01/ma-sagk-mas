
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import asyncio
import logging
import time
import json
from typing import Annotated, Literal, List, Any, Dict
from collections.abc import Mapping
from pydantic import ValidationError
# ========== Third-Party Packages ==========
from langgraph.graph import StateGraph, END
from langgraph.types import interrupt, Command
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser
from langgraph.checkpoint.memory import InMemorySaver

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import Profile
from src.agents_modules.perception.perception import PerceptionModule
from src.agents_modules.cognition.cognition_base import CognitionBase
from src.schemas.context_schema import ContextSchema
from src.schemas.unified import AgentTaskIdentity
from src.agents_modules.memory.memory_base import MemoryModule
from src.schemas.memory_item import MemoryItem, MsgRole
from src.schemas.learning_schema import (
    Reflection,
)
from src.schemas.agent_schema import (
AgentState,
TextAnswerOutput,
PDDLAnswerOutput,
FinalPlanSchema,
TaskTypeClassifierOutput,
GSM8KAnswerOutput,
)
from src.agents_modules.action_system.action_system_base import ActionSystem
from src.agents_modules.world_model.world_model_base import WorldModelBase
from src.agents_modules.world_model.state_model import StateSchema, TaskContext
from src.prompts.prompt_registry import (
    ASSEMBLE_PROMPT_TEXT,
    ASSEMBLE_PROMPT_PDDL,
    ASSEMBLE_PROMPT_PLAN,
    ASSEMBLE_PROMPT_CLASSIFY
)
from src.utils.scenario_registry import ScenarioRegistry
from src.utils.experiment.experiment_logger import ExperimentLogger
from src.utils.agent_utils.agent_utils import (
PromptContext,
extract_content,
task_feedback,
parse_pddl,
enrich_method,
optimise_prompt_with_llm,
evaluate_typewriter_task,
)
from config import BACKGROUND, ACTION_DESCRIPTION

# ===================================================================
#                   Environment & default constants
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
ProfilePrompt        = Annotated[str,              "profile_prompt"]
DetailedSubtasks     = Annotated[List[Dict],       "detailed_subtasks"]
CurrentDetailed      = Annotated[Dict[str,Any],    "current_detailed_subtask"]
DecisionStep         = Annotated[str,              "decision_step"]
DecisionParams       = Annotated[Dict[str, Any],   "decision_params"]
Status               = Annotated[str,              "status"]
LoopCount            = Annotated[int,              "loop_count"]
WorldState           = Annotated[Dict[str, Any],   "world_state"]
MemoryContext        = Annotated[Dict[str, Any],   "memory_context"]
IntermediateSteps    = Annotated[List[Dict],       "intermediate_steps"]
RouteKey             = Annotated[str,              "_route_key"]
InputText            = Annotated[str,              "input"]
PerceptionItem       = Annotated[Any,              "perception_item"]
PerceivePredicted    = Annotated[Dict[str, Any],   "perceive_predicted_states"]
PlannedSubtasks      = Annotated[List[Dict[str, Any]], "planned_subtasks"]
ActionResult         = Annotated[Dict[str, Any],   "action_result"]
ExperimentMetrics    = Annotated[Dict[str, Any],   "experiment_metrics"]

# ===================================================================
#                             METHOD
# ===================================================================

# ===================================================================
#                             CLASS: GeneralAgent
# ===================================================================
class GeneralAgent:
    """Comprehensive merged agent"""
    # ------------------------------ INIT ------------------------------
    def __init__(
        self,
        profile: Profile,
        environment_layout: dict,
        *,
        launch_gui: bool = False,
        llm_temperature: float = 0.0,
        max_loops: int = 5,
        perception: PerceptionModule | None = None,
        memory: MemoryModule   | None = None,
        cognition: CognitionBase | None = None,
        action_sys: ActionSystem | None = None,
        world_model: WorldModelBase | None = None,
        output_mode: Literal["auto","text","pddl","plan"] = "auto",
        human: bool = False,
        scenario: str | None = None,
    ) -> None:
        # ---- I/O queues ----------------------------------------------------
        self.input_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        # ---- Language models ----------------------------------------------
        self.llm = ChatOpenAI(model="gpt-4o", temperature=llm_temperature)
        self.aux_llm = ChatOpenAI(model="gpt-4o-mini", temperature=llm_temperature)

        # ---- Core modules --------------------------------------------------
        self.profile = profile

        self.perception = perception or PerceptionModule(
            name=f"{profile.basic.name}_perception",
            launch_gui=launch_gui,
            input_queue=self.input_queue,
            main_loop=asyncio.get_running_loop(),
        )

        self.memory = memory or MemoryModule(
            profile=profile,
            llm=self.llm,
            use_vectors=True,
        )

        self.cognition = cognition or CognitionBase(
            llm=self.llm,
            profile=profile,
        )

        self.world_model = world_model or WorldModelBase(
            profile=profile,
            llm=self.llm,
            environment_layout=environment_layout,
            llm_transition_extraction=True,
        )

        # ---- World model initialization -----------------------------------
        try:
            self.world_model.initialize()
            logger.info("WorldModel successfully initialized ✅")
        except Exception as exc:  # noqa: BLE001
            logger.exception("WorldModel initialization failed: %s", exc)

        # ---- Action system -------------------------------------------------
        self.action_sys = action_sys

        # ---- Scenario registry --------------------------------------------
        self.registry = ScenarioRegistry(llm=self.aux_llm)

        # ---- Termination criteria -----------------------------------------
        self.max_loops = max_loops

        # ---- Experiment & logging -----------------------------------------
        self.output_mode = output_mode
        self.human = human
        self.scenario = scenario
        self.experiment_logger = ExperimentLogger.instance()

        # ---- Internal state -----------------------------------------------
        self.task_counter: int = 0
        self.graph = self.build_graph()
        self.task_start_time: float | None = None

    # ===============================================================
    #                         GRAPH BUILDER
    # ===============================================================
    def build_graph(self):
        graph = StateGraph(AgentState)

        # --------------------------- INITIALIZE ---------------------------
        async def initialize(state: Dict[str, Any]):
            self.perception.log_to_gui("[Initialize] start", channel="log")

            world_state = await self.world_model.export_current_state()
            raw_profile_prompt = PromptContext(
                agent_profile=self.profile.build_system_prompt(),
            )
            profile_prompt = optimise_prompt_with_llm(raw_profile_prompt, self.llm)
            updates = {
                "profile_prompt": profile_prompt,
                "world_state": world_state,
                "loop_count": 0,
                "status": "initialized",
                "perception_item": state.get("perception_item"),
            }

            state.update(updates)

            self.perception.log_to_gui(f"[Initialize] Agent Profile:{updates['profile_prompt']}", channel="process")
            self.perception.log_to_gui(f"[Initialize] Current World State: {world_state}", channel="process")
            self.perception.log_to_gui("[Initialize] end", channel="log")
            return updates

        # --------------------------- ROUTER -------------------------------
        def route_msg_role(state: Dict[str, Any]):
            # Initialize or reset experiment metrics
            self.task_start_time = time.time()
            state.setdefault("experiment_metrics", {})
            state["experiment_metrics"] = {
                "start_time": time.time(),
                "steps": 0,
                "tool_calls": 0,
                "human_interventions": 0,
            }

            # Log routing start
            self.perception.log_to_gui("[Router] Dispatching...", channel="log")

            # Determine the message role
            perception_item = state.get("perception_item")
            if perception_item is None:
                role = MsgRole.TASK.value  # Default role when a perception item is missing
            else:
                if isinstance(perception_item, MemoryItem):
                    role = perception_item.msg_role.value
                    logger.info("[Router] Perception item is already a MemoryItem instance.")
                else:
                    perception_item = MemoryItem.model_validate(perception_item)
                    role = perception_item.msg_role.value
                    logger.info("[Router] Perception item validated and converted to MemoryItem. %s", role)

            # Log the determined role
            self.perception.log_to_gui(f"[Router] Message role: {role}", channel="log")

            # Return the routing decision
            return {"_route_key": role, "perception_item": perception_item,}

        # --------------------------- SKIP-PERCEIVE ------------------------
        async def skip_perceive(state: Dict[str, Any]):
            self.perception.log_to_gui("[SkipPerceive] start", channel="log")
            mi = state["perception_item"]

            self.perception.log_to_gui(f"[SkipPerceive] Perceive: {mi.content}", channel="log")
            logger.info("[SkipPerceive] msg_role=%s", mi.msg_role)

            # Ensure a working-memory session
            self.memory.start_task(mi.task_id or "task_unknown")

            # Update memories
            self.memory.add_perception(mi.task_id or "task_unknown", mi)

            # World-model update & prediction
            w_state = await self.world_model.update_state(mi)
            preds: Dict[str, Any] = {}
            p = self.world_model.transition_model.query_by_semantics(
                query=mi.content,
                top_k=1
            )
            preds[mi.task_id] = p

            updates = {
                "input": mi.content,
                "world_state": w_state,
                "perceive_predicted_states": preds,
            }
            self.perception.log_to_gui("[SkipPerceive] end", channel="log")
            return updates

        # --------------------------- UPDATE PROFILE ------------------------
        async def update_profile(state: Dict[str, Any]):
            self.perception.log_to_gui("[ProfileΔ] start", channel="log")
            mi: MemoryItem = state["perception_item"]
            delta = mi.meta.get("profile_delta", {}) if mi.meta else {}
            if delta:
                logger.info("[ProfileΔ] Applying: %s", delta)
                self.profile.merge(Profile(**delta))
            self.perception.log_to_gui("[ProfileΔ] end", channel="log")
            return {"status": "done"}

        # --------------------------- PERCEIVE ------------------------------
        async def perceive(state: Dict[str, Any]):
            raw_inp = state.get("input", "")
            self.perception.log_to_gui(f"[Perceive] start {raw_inp}", channel="log")
            result = self.perception(raw_inp)
            mi: MemoryItem = result["events"][0]

            # Working-memory session
            self.memory.start_task(mi.task_id)
            self.memory.add_perception(mi.task_id, mi)

            w_state = await self.world_model.update_state(mi)

            # World-model update & prediction
            preds: Dict[str, Any] = {}
            p = self.world_model.transition_model.query_by_semantics(
                query=raw_inp,
                top_k=1
            )
            preds[mi.task_id] = p

            updates = {
                "perception_item": mi,
                "world_state": w_state,
                "perceive_predicted_states": preds,
            }
            self.perception.log_to_gui("[Perceive] end", channel="log")
            return updates

        # --------------------------- INFER SCENARIO ---------------------------
        async def infer_scenario(state: Dict[str, Any]):
            task_id = state["perception_item"].task_id
            self.experiment_logger.start_task(
                task_id =task_id,
                goal=state.get("input", "")
            )

            if self.scenario is None:
                input_text = state["perception_item"].content if "perception_item" in state else state.get("input", "")
                if not input_text.strip():
                    scenario_label = "default"
                else:
                    scenario_label = self.registry.canonicalise(input_text)

                if isinstance(scenario_label, dict):
                    scenario_label = scenario_label.get("answer", "default")
                elif not isinstance(scenario_label, str):
                    scenario_label = "default"

                state["scenario"] = scenario_label
                logger.info(f"[Scenario] Inferred: {scenario_label}")
                self.perception.log_to_gui(
                    f"[Scenario] Inferred: {scenario_label}",
                    channel="log")
            else:
                scenario_label = self.scenario
                state["scenario"] = scenario_label
                logger.info(f"[Scenario] Current Scenario: {scenario_label}")

            return state

        # --------------------------- ENRICH META ---------------------------
        async def enrich_meta(state: Dict[str, Any]):
            self.perception.log_to_gui("[EnrichMeta] start", channel="log")
            w_state = await self.world_model.export_current_state()
            self.perception.log_to_gui("[EnrichMeta] end", channel="log")
            return enrich_method(
                state,
                llm=self.aux_llm,
                stm=self.memory.stm,
                agent_profile=self.profile,
                world_state=w_state,
                task_context="Enrich score of memory after perceive",
            )

        # --------------------------- QUERY MEMORY --------------------------
        async def query_memory(state: Dict[str, Any]):
            experiment_metrics = state.setdefault("experiment_metrics", {})
            memory_query_start_time = time.time()

            task_id = state["perception_item"].task_id
            self.perception.log_to_gui(
                f"[QueryMemory] start for task {task_id}",
                channel="log")

            wm_history = self.memory.get_working_memory_history(
                task_id, last_n=6, as_list=False
            )
            self.perception.log_to_gui(
                f"[QueryMemory] Working memory slices: {wm_history}",
                channel="thought"
            )

            mem_ctx: MemoryContext = state.get("memory_context", {})
            mem_ctx["wm_history"] = wm_history
            q = state["input"]

            if state["loop_count"] == 0:
                short_term_memory = self.memory.query_stm(q,1)
                for stm in short_term_memory:
                    self.memory.add_scratch(
                        task_id,
                        f"Related Short-term memory: {stm}")
                self.perception.log_to_gui(
                    f"[QueryMemory] Semantic Memory{short_term_memory}",
                    channel="thought")

                semantical_memory = self.memory.query_semantic_qdrant(q,1)
                for sm in semantical_memory:
                    self.memory.add_scratch(
                        task_id,
                        f"Related semantical memory for current task: {sm}"
                    )
                self.perception.log_to_gui(
                    f"[QueryMemory] Semantic Memory{semantical_memory}",
                    channel="thought")

                scenario_memory = self.memory.query_scenario_learning(
                    hint=f"First retrieve from the knowledge base (triples & prior runs) about the scenario 'MyJoghurt' for the task: {q}."
                         f"Given a natural-language task, return ALL necessary information for planning & execution"
                         f"- zones, conveyors (belt ids), switches (ids + allowed angles), sensors (ids), and valid actions with parameters."
                         f"- only those entities that are required for THIS task & route.",
                    k = 5
                )
                for scm in scenario_memory:
                    self.memory.add_scratch(
                        task_id,
                        f"Related scenario memory for current task: {scm}"
                    )
                self.perception.log_to_gui(
                    f"[QueryMemory] Scenario Memory{scenario_memory}",
                    channel="thought")

                procedure_memory = self.memory.query_procedure(q,1)
                for pm in procedure_memory:
                    self.memory.add_scratch(
                        task_id,
                        f"Related procedure for curren task:{pm}"
                    )
                self.perception.log_to_gui(
                    f"[QueryMemory] Procedure Memory{procedure_memory}",
                    channel="thought")

                recommendations = self.memory.recommend_next_procedures("default")
                for rec in recommendations:
                    self.memory.add_scratch(
                        task_id,
                        f"Recommendations for current task {rec}"
                    )
                self.perception.log_to_gui(
                    f"[QueryMemory] Recommendations{recommendations}",
                    channel="thought")

                mem_ctx.update({
                    "semantic": semantical_memory,
                    "scenario": scenario_memory,
                    "procedure": procedure_memory,
                    "short_term": short_term_memory,
                    "recommendations": recommendations,
                })

            state.update({"memory_context": mem_ctx})

            memory_query_end_time = time.time()
            experiment_metrics.update(
                {"memory_query_start_time": memory_query_start_time,
                 "memory_query_end_time": memory_query_end_time,
                 "memory_query_duration": memory_query_end_time - memory_query_start_time,
                 }
            )

            self.perception.log_to_gui("[QueryMemory] end", channel="log")
            return state

        # --------------------------- PLANNING ------------------------------
        async def planning(state: Dict[str, Any]):
            state["loop_count"] = state.get("loop_count", 0) + 1
            experiment_metrics = state.setdefault("experiment_metrics", {})
            planning_start_time = time.time()

            task_id = state["perception_item"].task_id
            goal = state["perception_item"].content

            # ~~~~~~ few-shot search + immediate learning ~~~~~~
            fewshots = self.memory.query_stm_fewshots(
                query=goal,
                task_type="planning",
                scenario=state.get("scenario", "default"),
                k=1
            ) # -> List[FewShotExample]
            fewshots_prompt = self.cognition.learn_immediate(
                task_type="planning",
                strategy=state.get("last_reasoner", "cot"),
                current_input=goal,
                fewshots=fewshots,
            )
            for fs in fewshots:
                self.memory.add_scratch(task_id, f"Fewshot: {fs}")

            self.perception.log_to_gui(f"[Planning] Fewshots for current task: {fewshots}",
                                       channel="thought")

            mem_ctx: MemoryContext = state.get("memory_context", {})
            mem_ctx["fewshots"] = fewshots_prompt

            predicted_paths = None
            query_similar_transitions = None

            try:
                sim = self.world_model.transition_model.query_by_semantics(query=goal, top_k=1) or []
                sim_list = [f"{r['action']}:{r['src']}->{r['node_id']}" for r in sim]
                mem_ctx["wm_query_similar_transitions"] = sim_list
                self.perception.log_to_gui(
                    f"[Planning] WM similar transitions: {query_similar_transitions}",
                    channel="thought"
                )
                predicted_paths = self.world_model.transition_model.query_paths_bfs_fuzzy(
                    self.world_model.state_model.state,
                    top_k=1,
                )
                path_list = []
                for pth in predicted_paths:
                    path_list.append(" | ".join(f"{s}->{d}:{a}" for s, d, a, _ in pth))
                mem_ctx["wm_predicted_paths"] = path_list
                self.perception.log_to_gui(
                    f"[Planning] WM path candidates: {predicted_paths}",
                    channel="thought"
                )
            except Exception as e:
                self.perception.log_to_gui(
                    f"[Planning] WM path query failed: {e}", channel="log"
                )

            self.perception.log_to_gui(f"[Planning] start for task {task_id}",
                                       channel="process")

            ctx = dict(
                profile=self.profile.build_system_prompt(),
                memory_context=state.get("memory_context", {}),
                predicted_states=state.get("perceive_predicted_states", {}),
                env_map =BACKGROUND,
            )

            available_tools = list(self.action_sys.toolkit.keys())
            available_reasoners = list(self.cognition.reasoning_controller.agent_map.keys())

            available_steps = {
                # "tool_use": available_tools,
                # "deep_reasoning": available_reasoners,
                "primitive_reasoning": available_reasoners,
            }
            planner_name, subtasks = self.cognition.plan(
                goal=goal,
                scenario=state.get("scenario", "default"),
                context=ctx,
                available_steps=available_steps,
            )

            self.memory.add_dialogue(
                task_id,
                "system",
                f"Choosed planner: {planner_name}"
            )
            for subtask in subtasks:
                self.memory.add_dialogue(
                    task_id,
                    "system",
                    f"Subtask from {planner_name}: {subtask}"
                )
            self.perception.log_to_gui(
                f"[Planning] Subtasks from {planner_name}: {subtasks}",
                channel="thought"
            )

            self.experiment_logger.log_plan(task_id, planner_name, subtasks)

            state.update({
                "memory_context": mem_ctx,
                "last_planner": planner_name,
                "planned_subtasks": subtasks,
                "status": "continue" if subtasks else "done",
            })

            planning_end_time = time.time()
            planning_duration = planning_end_time - planning_start_time
            experiment_metrics.update({
                "planning_start_time": planning_start_time,
                "planning_end_time": planning_end_time,
                "planning_duration": planning_duration,
                "plan_step_count": len(subtasks),
            })

            mental_state = StateSchema(
                agent_profile=self.profile.to_dict(),
                task_context=TaskContext(
                    role="planner",
                    task_id=task_id,
                    task_status="planning",
                    current_action=planner_name,
                    event="planner_selected",
                    location=state.get("scenario", "default"),
                    entities=[],
                ),
            )
            prev_state = await self.world_model.export_current_state()
            await self.world_model.record_transition(
                source_state_dict=prev_state,
                action=f"[plan:{planner_name}]",
                target_state_dict=mental_state.model_dump(exclude_none=True),
                probability=1.0,
                reward=0.0,
                full_mode=True,
            )
            state.update({"mental_state": mental_state.model_dump()})

            self.perception.log_to_gui("[Planning] end", channel="log")
            return state

        # --------------------------- ROUTE_SUBTASK -----------------------------
        async def route_subtask(state: dict) -> dict:
            """
            Determine the type of the current subtask and update the state with the next step status.
            """
            subtasks = state.get("planned_subtasks", [])
            pending_counter = {"tool_use": 0, "deep_reasoning": 0, "primitive_reasoning": 0}
            for sub in subtasks:
                step = sub.get("step", "")
                if step in pending_counter:
                    pending_counter[step] += 1

            state["pending_subtasks"] = pending_counter
            pending = state.get("pending_subtasks")
            ticks = state.setdefault("wait_ticks", 0) + 1

            if not subtasks:

                if all(v == 0 for v in pending.values()):
                    if "pending_assemble" in state:
                        logger.info("[Route] All subtasks done. Triggering final_assemble.")
                        subtask = state.pop("pending_assemble")
                        state.update({
                            "current_subtask": subtask,
                            "decision_step": subtask["step"],
                            "decision_params": subtask.get("params", {}),
                            "status": "assemble"
                        })
                    else:
                        logger.info("[Route] All subtasks done. Marking as complete.")
                        state.update({"status": "done"})
                else:
                    ticks += 1
                    state["wait_ticks"] = ticks
                    state.update({"status": "waiting"}) if ticks < 5 else "done"
                return state

            # Retrieve the next subtask from the queue
            subtask = subtasks.pop(0)
            step = subtask.get("step", "")
            params = subtask.get("params", {})

            em = state.get("experiment_metrics", {})
            em["steps"] = em.get("steps", 0) + 1
            state["experiment_metrics"] = em

            # Determine routing status based on a subtask step
            if step == "tool_use":
                status = "tool_use"
                logger.info("[Route] Routing to tool usage.")
            elif step == "deep_reasoning":
                status = "deep_reasoning"
                logger.info("[Route] Routing to deep reasoning.")
            elif step == "primitive_reasoning":
                status = "primitive_reasoning"
                logger.info("[Route] Routing to primitive reasoning.")
            elif step == "final_assemble":
                logger.info("[Route] Detected final_assemble, storing for later.")
                state["pending_assemble"] = subtask
                return await route_subtask(state)
            else:
                status = "invalid_step"
                logger.warning(f"[Route] Unrecognized subtask step: '{step}'")

            pending[step] += 1

            # Update state with the current decision and routing information
            state.update({
                "current_subtask": subtask,
                "decision_step": step,
                "decision_params": params,
                "planned_subtasks": subtasks,
                "status": status
            })

            logger.debug(f"[Route] Updated state: {state}")
            return state

        # --------------------------- TOOL USE -----------------------------
        async def tool_use(state: dict) -> dict:
            """
            Execute the tool function registered in the toolkit.
            """
            task_id = state["perception_item"].task_id
            em = state.get("experiment_metrics", {})
            em["tool_calls"] = em.get("tool_calls", 0) + 1
            state["experiment_metrics"] = em

            params = state.get("decision_params", {})
            tool = params.get("tool")
            tool_params = params.get("params", {})
            if not isinstance(tool_params, Mapping):
                tool_params = {"tool_input": tool_params}

            if not tool:
                logger.warning("[ToolUse] Missing tool name in decision_params.")
                return {"tool_result": {"error": "Missing tool name"}}

            logger.info(f"[ToolUse] Executing tool '{tool}' with parameters: {tool_params}")

            step_start = time.perf_counter()
            try:
                # Construct a standard tool request list
                tool_requests = [{"tool": tool, "params": tool_params}]

                # Call ActionSystem to execute the tool
                results = self.action_sys.use_tools(tool_requests)
                state["tool_results"] = results
                logger.info(f"[ToolUse] Received tool results: {results}")
            except Exception as e:
                logger.exception(f"[ToolUse] Exception occurred while calling tool '{tool}': {e}")
                return {"tool_result": {"error": f"Exception occurred: {str(e)}"}}

            self.experiment_logger.log_action(task_id, f"tool::{tool}", tool_params, results[0])

            # Track the tool usage history
            tool_trace = state.setdefault("tool_trace", [])
            tool_trace.extend(results or [])

            global_trace = state.setdefault("_tool_trace_accum", [])
            global_trace.extend(results or [])

            state.get("pending_subtasks")["tool_use"] -= 1
            # Return the first result (expected to be a single tool call)

            tool_use_state = StateSchema(
                agent_profile=self.profile.to_dict(),
                task_context=TaskContext(
                    role="tool_user",
                    task_id=state["perception_item"].task_id,
                    task_status="executing_tool",
                    current_action=tool,
                    event="tool_used",
                    location=state.get("scenario", "default"),
                    entities=[
                        {"type": "tool", "value": tool},
                        {"type": "params", "value": tool_params},
                        {"type": "success", "value": "success"}
                    ]
                ),
                meta={
                    "tool_result": results,
                }
            )
            prev_state = state.get("mental_state", {})
            if prev_state:
                await self.world_model.record_transition(
                    source_state_dict=prev_state,
                    action=f"[Tool:{tool}]",
                    target_state_dict=tool_use_state.model_dump(),
                    probability=1.0,
                    reward=0.0,
                    full_mode=True,
                )
                state.update({"mental_state": tool_use_state.model_dump()})

            act_res = state.setdefault("action_result", {})
            act_res.update({
                "mode": "tool_use",
                "executed_steps": results,
                "primary": {
                    "success": all(r.get("result", {}) for r in results),
                    "error":all(r.get("error", {}) for r in results)
                }
            })
            act_res.setdefault("feedback", None)
            state["action_result"] = act_res

            return state

        # --------------------------- REASONING -----------------------------
        async def deep_reasoning(state: dict) -> dict:
            """
            Perform deep reasoning using the cognitive module.
            """
            task_id = state["perception_item"].task_id
            subtask = state.get("current_subtask", {})
            params = state.get("decision_params", {})
            strategy = params.get("strategy", "")
            input_ = subtask.get("description", "")

            if not input_:
                logger.warning("[DeepReasoning] Missing input for reasoning.")
                return {"reasoning_result": {"error": "Missing input"}}

            logger.info("[DeepReasoning] Starting reasoning with CoT strategy.")

            try:
                # Invoke the reasoning engine
                result = self.cognition.reason(
                    scenario=state.get("scenario", "default"),
                    strategy=strategy,  # Reasoning strategy (can be made configurable)
                    observation=input_,
                    ctx={
                        "memory": state.get("memory_context", {}),
                        "tools": state.get("tool_trace", [])
                    },
                    schema=None  # Default schema: plain text output
                )
                logger.info(
                    f"[DeepReasoning] Reasoning completed. Thought: {result.get('thought')}, Decision: {result.get('decision')}")
            except Exception as e:
                logger.exception(f"[DeepReasoning] Exception occurred during reasoning: {e}")
                return {"reasoning_result": {"error": f"Exception occurred: {str(e)}"}}

            # Record intermediate reasoning step
            intermediate_steps = state.setdefault("intermediate_steps", [])
            intermediate_steps.append({
                "last_reasoner": result.get("strategy", ""),
                "thought": result.get("thought", ""),
                "decision": result.get("decision", "")
            })
            self.experiment_logger.log_reasoning(
                task_id,
                result.get("strategy", ""),
                result.get("thought", ""),
                result.get("decision", "")
            )

            state.get("pending_subtasks")["deep_reasoning"] -= 1

            reason_state = StateSchema(
                agent_profile=self.profile.to_dict(),
                task_context=TaskContext(
                    role="reasoner",
                    task_id=task_id,
                    task_status="reasoning",
                    current_action="reason",
                    event="reasoner_decided",
                    location=state.get("scenario", "default"),
                    entities=[{"type": "goal", "value": subtask.get("description")}]
                ),
                meta={
                    "reasoner": result["strategy"],
                    "thought": result["thought"],
                    "decision": result["decision"]
                }
            )
            prev_state = state.get("mental_state", {})
            await self.world_model.record_transition(
                source_state_dict=prev_state,
                action=f"[Reason:{result.get("strategy", "")}]",
                target_state_dict=reason_state.model_dump(exclude_none=True),
                probability=1.0,
                reward=0.0,
                full_mode=True,
            )
            state.update({"mental_state": reason_state.model_dump()})

            return {"reasoning_result": result, "intermediate_steps": intermediate_steps,}

        async def primitive_reasoning(state: Dict[str, Any]):
            experiment_metrics = state.setdefault("experiment_metrics", {})
            reasoning_start_time = time.time()

            available_steps = list(self.action_sys.action_registry.keys()) if self.action_sys.action_registry else []
            steps_block = "\n".join(f"- {step}" for step in available_steps) or "- (no actions)"

            task_id = state["perception_item"].task_id
            self.perception.log_to_gui(
                f"[Reasoning] start for task {task_id}",
                channel="log"
            )

            if not state.get("planned_subtasks"):
                state["status"] = "done"
                return state

            subtask = state.get("current_subtask", {})
            self.memory.add_scratch(
                task_id,
                f"Reasoning for Current subtask: {subtask}"
            )
            self.perception.log_to_gui(
                f"[Reasoning] Current subtask {subtask}",
                channel="log"
            )

            # Query fewshots
            fewshots = self.memory.query_stm_fewshots(
                query=subtask.get("description", str(subtask)),
                task_type="reasoning",
                strategy=state.get("last_reasoner", "cot"),
                k=1
            )
            self.cognition.learn_immediate(
                task_type="reasoning",
                current_input=subtask.get("description", str(subtask)),
                fewshots=fewshots,
            )
            for fs in fewshots:
                self.memory.add_scratch(task_id, f"Fewshot: {fs}")
            self.perception.log_to_gui(
                f"[Reasoning] Fewshots for current subtask: {fewshots}",
                channel="thought"
            )

            # Query relevant memory
            memory_ctx = state.get("memory_context", {})
            context_snips = []
            for v in memory_ctx.values():
                if isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            if "text" in item:
                                context_snips.append(str(item["text"]))
                            elif "content" in item:
                                context_snips.append(str(item["content"]))
                            else:
                                context_snips.append(json.dumps(item, ensure_ascii=False))
                        else:
                            context_snips.append(str(item))

            scenario_memory_for_subtask = self.memory.query_scenario_learning(
                hint = f"First retrieve from the knowledge base (triples & prior runs) about the scenario 'MyJoghurt' for the task: {json.dumps(subtask, ensure_ascii=False)}."
                       f"Given a natural-language task, return ALL necessary information for planning & execution"
                       f"- zones, conveyors (belt ids), switches (ids + allowed angles), sensors (ids), and valid actions with parameters."
                       f"- only those entities that are required for THIS task & route."
            )
            context_snips.append(json.dumps(scenario_memory_for_subtask, ensure_ascii=False))

            semantic_memory_for_subtask = self.memory.query_semantic_qdrant(
                query=json.dumps(subtask, ensure_ascii=False),
            )
            context_snips.append(str(semantic_memory_for_subtask))

            prompt = """
            Validate whether subtask parameters are complete, if not, reason step by step to refine according background and context.If there are any missing steps according to the background check, they need to be supplemented\n
            """
            full_ctx = {
                "few_shots": fewshots,
                "external": {
                    "overall_goal": state["perception_item"].content,
                    "prompt": prompt,
                    "Background": f"The generated plan must satisfied:\n {BACKGROUND}\n",
                    "available_steps": f"Choose the action `step` strictly from {steps_block}, DO NOT invent new steps.\n",
                    "description_for_available_steps": f"The action name and correspond parameters must satisfied:\n {ACTION_DESCRIPTION}\n",
                },
                "last_reflection": state.get("last_reflection", []),
                "context_snips": context_snips
            }
            params = state.get("decision_params", {})
            strategy = params.get("strategy", "")
            res = self.cognition.reason(
                state.get("scenario", "default"),
                #subtask.get("description", str(subtask)),
                str(subtask),
                full_ctx,
                FinalPlanSchema,
                strategy=strategy
            )

            # write WM dialogue & scratch
            self.memory.add_dialogue(
                state["perception_item"].task_id,
                role = "system",
                content = f"Choosen reasoning strategy: {res['strategy']}",
            )
            self.perception.log_to_gui(
                f"Choosen reasoning strategy: {res['strategy']}",
                channel="thought"
            )

            self.memory.add_dialogue(
                state["perception_item"].task_id,
                role="assistant",
                content=f"Thought: {res['thought']} — Decision: {res['decision']}",
            )
            self.perception.log_to_gui(
                f"Thought: {res['thought']} — Decision: {res['decision']}",
                channel="thought"
            )

            existing_intermediate_steps = state.get("intermediate_steps", [])
            existing_intermediate_steps.append({
                "thought": res["thought"],
                "decision": res["decision"],
                "last_reasoner": res["strategy"],
                "subtask": subtask,
                "memory_for_subtask": context_snips,
            })
            self.experiment_logger.log_reasoning(
                task_id,
                res.get("strategy", ""),
                res.get("thought", ""),
                res.get("decision", "")
            )

            updates = {
                "current_subtask": subtask,
                "last_reasoner": res["strategy"],
                "current_thought": res["thought"],
                "decision": res["decision"],
                "intermediate_steps": existing_intermediate_steps,
            }

            state.update(updates)

            reasoning_end_time = time.time()
            reasoning_duration = reasoning_end_time - reasoning_start_time
            experiment_metrics.update({
                f"{subtask.get('step', str(subtask))}_reasoning_start_time": reasoning_start_time,
                f"{subtask.get('step', str(subtask))}_reasoning_end_time": reasoning_end_time,
                f"{subtask.get('step', str(subtask))}_reasoning_duration": reasoning_duration,
            })

            state.get("pending_subtasks")["primitive_reasoning"] -= 1

            reason_state = StateSchema(
                agent_profile=self.profile.to_dict(),
                task_context=TaskContext(
                    role="reasoner",
                    task_id=task_id,
                    task_status="reasoning",
                    current_action="reason",
                    event="reasoner_decided",
                    location=state.get("scenario", "default"),
                    entities=[{"type": "goal", "value": subtask.get("description")}]
                ),
                meta={
                    "reasoner": res["strategy"],
                    "thought": res["thought"],
                    "decision": res["decision"]
                }
            )
            prev_state = state.get("mental_state", {})
            await self.world_model.record_transition(
                source_state_dict=prev_state,
                action=f"[Reason:{res.get("strategy", "")}]",
                target_state_dict=reason_state.model_dump(exclude_none=True),
                probability=1.0,
                reward=0.0,
                full_mode=True,
            )
            state.update({"mental_state": reason_state.model_dump()})

            self.perception.log_to_gui("[Reasoning] end", channel="log")
            return state

        # --------------------------- ASSEMBLE ------------------------
        async def assemble(state: dict):
            """
            Assemble the final response (text, plan, or PDDL) using tool traces,
            reasoning steps, and memory context.
            """
            # ---------- 1. Extract state info ----------
            question = state["perception_item"].content
            tool_trace = state.get("tool_trace", [])
            intermediate_steps = state.get("intermediate_steps", [])
            original_plan = state.get("planned_subtasks", [])
            memory_context = state.get("memory_context", {}).copy()

            # ---------- 2. Build prompt components ----------

            tools_used = "\n".join(
                f"{entry['tool']}({entry['params']}) → {entry.get('result', entry.get('error'))}"
                for entry in tool_trace
            )
            reasoning_trace = "\n".join(
                f"{step['last_reasoner']}: {step['decision']}"
                for step in intermediate_steps
            )
            merged_snips = []
            for step in intermediate_steps:
                rm = step.get("memory_for_subtask")
                if isinstance(rm, dict):
                    snips = rm.get("context_snips", [])
                elif isinstance(rm, list):
                    snips = rm
                else:
                    snips = []
                if isinstance(snips, list):
                    for s in snips:
                        merged_snips.append(s if isinstance(s, str) else json.dumps(s, ensure_ascii=False))

            memory_context.setdefault("primitive_retrieved", {})
            memory_context["primitive_retrieved"]["context_snips"] = merged_snips

            context_snippet = "\n".join(f"- {k}: {v}" for k, v in memory_context.items())
            plan_snippet = json.dumps(original_plan, indent=2) if original_plan else ""

            # ---------- 3. Determine output mode ----------
            fixed_mode = self.output_mode
            if fixed_mode != "auto":
                execution_mode = fixed_mode
                logger.info(f"[Assemble] Using fixed output_mode='{execution_mode}'")
            else:
                # Use classifier LLM to determine appropriate mode
                try:
                    classifier_parser = PydanticOutputParser(pydantic_object=TaskTypeClassifierOutput)
                    classification_prompt = PromptTemplate(
                        template=ASSEMBLE_PROMPT_CLASSIFY,
                        input_variables=[
                            "background",
                            "question",
                            "context_snips",
                            "tools_used",
                            "reasoning_trace",
                            "action_space",
                            "plan_snip"
                        ],
                        partial_variables={"format_instructions": classifier_parser.get_format_instructions()}
                    ).format(
                        background= BACKGROUND,
                        question=question,
                        context_snips=context_snippet,
                        tools_used="tools_used",
                        reasoning_trace=reasoning_trace,
                        action_space=ACTION_DESCRIPTION,
                        plan_snip="plan_snippet",
                    )
                    classification_result = self.aux_llm.invoke(classification_prompt)
                    execution_mode = classifier_parser.parse(extract_content(classification_result)).execution_mode
                except Exception as e:
                    logger.warning(f"[Assemble] Classification failed. Defaulting to 'text'. Error: {e}")
                    execution_mode = "text"

            # ---------- 4. Prepare final prompt ----------
            SCHEMA_MAP = {
                "text": FinalPlanSchema,
                "pddl": PDDLAnswerOutput,
                "plan": FinalPlanSchema,
            }
            PROMPT_MAP = {
                "text": ASSEMBLE_PROMPT_PLAN,
                "pddl": ASSEMBLE_PROMPT_PDDL,
                "plan": ASSEMBLE_PROMPT_PLAN,
            }

            output_schema = SCHEMA_MAP.get(execution_mode, TextAnswerOutput)
            output_prompt_template = PROMPT_MAP.get(execution_mode, ASSEMBLE_PROMPT_TEXT)

            parser = PydanticOutputParser(pydantic_object=output_schema)
            try:
                final_prompt = PromptTemplate(
                    template=output_prompt_template,
                    input_variables=[
                        "background",
                        "question",
                        "context_snips",
                        "tools_used",
                        "reasoning_trace",
                        "action_space",
                        "plan_snip"
                    ],
                    partial_variables={"format_instructions": parser.get_format_instructions()}
                ).format_prompt(
                    background=BACKGROUND,
                    question=question,
                    context_snips=context_snippet,
                    tools_used=tools_used,
                    reasoning_trace=reasoning_trace,
                    action_space=ACTION_DESCRIPTION,
                    plan_snip=plan_snippet,
                )
            except Exception as e:
                logger.error(f"[Assemble] Prompt formatting failed: {e}")
                return {"assembly": {"error": "Prompt rendering failed"}}

            # ---------- 5. Invoke LLM and parse response ----------
            try:
                raw_llm_output = self.llm.invoke(final_prompt)
                parsed_output = parser.parse(extract_content(raw_llm_output))
            except Exception as e:
                logger.warning(f"[Assemble] Parsing failed. Fallback to plain text. Error: {e}")
                parsed_output = output_schema(execution_mode="text",
                                              answer=extract_content(raw_llm_output).strip())

            # ---------- 6. Store and return result ----------
            assembled_dict = parsed_output.model_dump()
            state["assembled_result"] = assembled_dict
            self.perception.log_to_gui(
                f"[Assemble Result] end: {assembled_dict}",
                channel="human_review"
            )

            return {
                "assembled_result": assembled_dict,
                "tool_trace": tool_trace,
            }

        # --------------------------- HUMAN IN LOOP ------------------------
        async def human_review_plan(state: dict) -> Command[Literal["execute_action"]]:
            tool_trace = state.get("tool_trace", [])
            result_to_use = state.get("assembled_result", {})
            if self.human:
                try:
                    req = {
                        "id": f"plan-{state['perception_item'].task_id}-{int(time.time() * 1000)}",
                        "mode": state["assembled_result"].get("execution_mode", "plan"),
                        "raw": state["assembled_result"],
                        "task_id": state["perception_item"].task_id,
                    }
                    result_to_use = await self.perception.request_review(req)  # <- await GUI 回写
                    em = state.setdefault("experiment_metrics", {})
                    em["human_interventions"] = em.get("human_interventions", 0) + 1
                except Exception as e:
                    logger.exception("Human review failed, fallback to assembled_result: %s", e)
                    result_to_use = state["assembled_result"]
            return Command(goto="execute_action", update={"assembled_result": result_to_use, "tool_trace": tool_trace})

        # --------------------------- EXECUTE ACTION ------------------------
        async def execute_action(state: Dict[str, Any]) -> Dict[str, Any]:
            """
            Execute actions based on the given execution mode in the assembled result.
            """
            self.perception.log_to_gui("[ActionExecution] 🚀 Start execution", channel="process")
            start_time = time.time()

            task_id = state["perception_item"].task_id
            result = state.get("assembled_result", {})
            execution_mode = self.output_mode
            plan_steps = result.get("plan", [])
            # direct_answer = result.get("answer", "")
            direct_answer = json.dumps(result, ensure_ascii=False)
            executed_steps = []
            executed_count = 0

            # ---------- Helper: Run a single action step ----------
            def _execute_step(step_name: str, params: Dict[str, Any]):
                nonlocal executed_count

                t0 = time.perf_counter()
                step_result = self.action_sys.execute_action(step_name, params)

                self.experiment_logger.tick_cycle_time(task_id)
                self.experiment_logger.log_action(task_id, step_name, params, step_result)

                executed_steps.append({"step": step_name, "result": step_result})
                executed_count += 1

            # ---------- Mode: TEXT ----------
            if execution_mode == "text":
                logger.info("[ActionExecution] Mode 'text': returning direct answer.")
                state["final_output"] = direct_answer
                self.experiment_logger.tick_cycle_time(task_id)
                self.perception.log_to_gui("[ActionExecution] Mode=text, returning answer only", channel="process")

            # ---------- Mode: PDDL ----------
            elif execution_mode == "pddl":
                logger.info("[ActionExecution] Mode 'pddl': parsing and executing PDDL plan.")
                try:
                    parsed_steps = parse_pddl(result.get("pddl_plan", ""))
                    state["final_output"] = parsed_steps
                except Exception as e:
                    logger.warning(f"[ActionExecution] Failed to parse PDDL: {e}")
                    parsed_steps = []

                for step in parsed_steps:
                    _execute_step(step["action"], step.get("params", {}))

            # ---------- Mode: PLAN ----------
            elif execution_mode == "plan":
                logger.info("[ActionExecution] Mode 'plan': executing structured plan steps.")
                for subtask in plan_steps:
                    _execute_step(subtask.get("step"), subtask.get("params", {}))

            # ---------- Update World Model Transitions ----------
            for record in executed_steps:
                step_name = record.get("step")
                result_data = record.get("result", {})
                success = result_data.get("success", False)

                prev_world_state = state.get("world_state")
                predicted_next = state.get("perceive_predicted_states", {}).get(step_name)

                if success and prev_world_state and predicted_next is not None:
                    try:
                        next_state = (
                            predicted_next.model_dump() if hasattr(predicted_next, "model_dump") else predicted_next
                        )
                        await self.world_model.update_transitions(
                            single=(prev_world_state, step_name, next_state, 1.0, 1.0),
                            full_mode=False,
                        )
                        state["world_state"] = next_state
                        self.perception.log_to_gui("[ActionExecution] ✅ Transition updated", channel="process")
                    except Exception as e:
                        logger.warning(f"[ActionExecution] Failed to update world model transition: {e}")

            # ---------- Record Execution Metrics ----------
            end_time = time.time()
            duration = end_time - start_time

            metrics = state.setdefault("experiment_metrics", {})
            prev_count = metrics.get("executed_action_count", 0)
            metrics.update({
                "execution_mode": execution_mode,
                "executed_action_count": prev_count + executed_count,
                "action_execution_start_time": start_time,
                "action_execution_end_time": end_time,
                "action_execution_duration": duration,
            })

            # ---------- Package Results ----------
            state["final_output"] = direct_answer if execution_mode == "text" else executed_steps

            # ---------- Final Logs ----------
            self.perception.log_to_gui(
                f"[ActionExecution] ✅ Finished mode={execution_mode}, actions={executed_count}, duration={duration:.2f}s",
                channel="process"
            )
            logger.info(
                f"[ActionExecution] Execution complete: mode={execution_mode}, steps={executed_count}, duration={duration:.2f}s"
            )

            return state

        # --------------------------- FEEDBACK ---------------------------- #
        async def wait_external_feedback(state: dict[str, Any]) -> dict[str, Any]:
            predicted_output = state.get("final_output", "")
            logger.info("[interrupt_external_feedback] Waiting external feedback for %s", predicted_output)
            result = interrupt({"predicted_output": predicted_output})
            logger.info("[interrupt_external_feedback] Returning %s", result)
            return {
                    "feedback_item": result["feedback_item"]
                }

        async def feedback(state: Dict[str, Any]):
            mi = state.get("feedback_item")
            if mi is not None and not isinstance(mi, MemoryItem):
                mi = MemoryItem.model_validate(mi)
                state["feedback_item"] = mi

            if "action_result" not in state:
                mi = state.get("feedback_item")
                meta = getattr(mi, "meta", {}) if mi else {}
                state["action_result"] = {
                    "primary": {
                        "success": meta.get("success"),
                        "predicted": meta.get("predicted"),
                        "gold": meta.get("gold"),
                        "resource_cost": meta.get("resource_cost"),
                        "error": meta.get("error"),
                        "score": meta.get("score"),
                    }
                }

            if mi and mi.agent_id != self.profile.basic.name:
                # Only bench‑runner (or any external agent) counts
                self.task_counter += 1

            # ---------- 1. Timing Metrics ----------
            metrics = state.setdefault("experiment_metrics", {})
            task_end_time = time.time()
            task_duration = task_end_time - self.task_start_time

            metrics.update({
                "task_end_time": task_end_time,
                "task_duration": task_duration,
            })

            self.perception.log_to_gui(
                "[Feedback] ⏳ Start feedback processing", channel="log")

            # ---------- 2. Extract Feedback Data ----------
            primary = state["action_result"]["primary"]
            feedback_data = {
                "success": primary.get("success"),
                "predicted": primary.get("predicted", ""),
                "gold": primary.get("gold", ""),
                "completion_time": task_duration,
                "resource_cost": primary.get("resource_cost", ""),
                "errors": primary.get("error", ""),
                "productivity_score": primary.get("score", ""),
            }
            logger.info(f"[Feedback] Action result initialized from meta: {feedback_data}")

            self.perception.log_to_gui(
                f"[Feedback] 📊 Feedback: {feedback_data}",
                channel="thought"
            )

            # ---------- 3. Create Feedback Memory Item ----------
            feedback_item = task_feedback(
                feedback=feedback_data,
                task_id=state["perception_item"].task_id,
                agent_id=self.profile.basic.name,
            )
            feedback_item.msg_role = MsgRole.FEEDBACK

            self.memory.add_perception(feedback_item.task_id, mi)
            self.memory.add_to_stm(mi)

            # ---------- 4. Prepare Cleaned Memory Context ----------
            raw_memory_context = state.get("memory_context", {})
            scenario = state.get("scenario", "default")
            if isinstance(scenario, dict):
                scenario = scenario.get("answer", "default")
            raw_memory_context["scenario"] = scenario

            cleaned_context: Dict[str, List[str]] = {}
            for key, value in raw_memory_context.items():
                items = value if isinstance(value, list) else [value]
                stringified_items = []
                for item in items:
                    if isinstance(item, str):
                        stringified_items.append(item)
                    else:
                        try:
                            stringified_items.append(json.dumps(item, ensure_ascii=False))
                        except Exception:
                            stringified_items.append(str(item))
                cleaned_context[key] = stringified_items

            # ---------- 5. Build Context Schema ----------
            identity = AgentTaskIdentity(
                agent_id=self.profile.basic.name,
                task_id=feedback_item.task_id,
                task_type="generic",
                scenario=scenario,
            )
            context_schema = ContextSchema(
                identity=identity,
                memory_context=cleaned_context,
            )

            # ---------- 6. Learn from Feedback ----------
            self.cognition.learn_task_feedback(
                feedback=feedback_data,
                context=context_schema,
                agent_id=self.profile.basic.name,
                reasoner_name=state.get("last_reasoner", "default"),
                planner_name=state.get("last_planner", "default"),
            )

            self.perception.log_to_gui(
                "[Feedback] ✅ End feedback processing",
                channel="log"
            )
            return {
                "feedback_item": feedback_item,
                "action_result": state["action_result"],
                "lt_counter": self.task_counter,
            }

        # --------------------------- SHORT-TERM LEARN -----------------------
        async def short_term_learn(state: Dict[str, Any]):
            """
            Run short-term learning based on the current reasoning cycle.
            Includes reflection, correction, and few-shot generation.
            """
            self.perception.log_to_gui(
                "[ShortTermLearn] 🚀 Start short-term learning",
                channel="log")

            current_thought = state.get("current_thought", "")
            perception_item = state["perception_item"]
            primary_result = state.get("action_result", {}).get("primary", {})
            current_action = dict(state["current_subtask"], result=primary_result)

            # ---------- 1. Unpack and normalize context ----------
            memory_context = state.get("memory_context", {}).copy()
            for key in ["scenario", "fewshots", "wm_query_similar_transitions", "wm_predicted_paths"]:
                if key in memory_context and not isinstance(memory_context[key], list):
                    memory_context[key] = [memory_context[key]]

            # Normalize scenario
            scenario = memory_context.get("scenario", "default")
            if isinstance(scenario, dict):
                scenario = scenario.get("answer", "default")
            elif isinstance(scenario, str):
                scenario = [scenario]
            memory_context["scenario"] = scenario if isinstance(scenario, list) else [str(scenario)]

            # Normalize procedure steps
            procedure_raw = memory_context.get("procedure", [])
            memory_context["procedure"] = [
                step["text"] if isinstance(step, dict) and "text" in step else str(step)
                for step in procedure_raw
            ]

            # Normalize working memory history
            wm_history = memory_context.get("wm_history")
            memory_context["wm_history"] = [wm_history] if isinstance(wm_history, str) else wm_history or []

            # ---------- 2. Extract reasoning chain ----------
            reasoning_chain = [
                step["thought"].final_answer if hasattr(step["thought"], "final_answer") else str(step["thought"])
                for step in state.get("intermediate_steps", [])
            ]

            # ---------- 3. Build learning context schema ----------
            identity = AgentTaskIdentity(
                agent_id=self.profile.basic.name,
                task_id=perception_item.task_id,
                task_type=getattr(perception_item, "type", "generic"),
                scenario=state.get("scenario", "default"),
            )

            context_schema = ContextSchema(
                identity=identity,
                memory_context=memory_context,
                predicted_states=state.get("predicted_states", {}),
                current_subtask=state.get("current_subtask", {}),
                reasoning_chain=reasoning_chain,
            )

            # ---------- 4. Define learning output handler ----------
            async def handle_learning_output(learning_output: dict):
                # Handle world model corrections
                for update in learning_output.get("wm_update", []) or []:
                    try:
                        await self.world_model.correct_model(update)
                        logger.info("[ShortTermLearn] ✅ World model updated")
                    except Exception as e:
                        logger.error(f"[ShortTermLearn] ❌ WM update failed: {e}")

                # Handle reflections and few-shot generation
                def create_reflection(ref, target_label):
                    return Reflection(
                        level="mid",
                        target="strategy",
                        details=ref["issue"],
                        suggestion=ref["suggestion"],
                        update_target=target_label,
                    )

                for ref_key, target in (("reasoning_reflection", "reasoner"), ("planning_reflection", "planner")):
                    ref_data = learning_output.get(ref_key)
                    if not ref_data:
                        continue

                    try:
                        reflection = create_reflection(ref_data, target)
                        fewshot = self.cognition.convert_reflection_to_fewshot(
                            reflection=reflection,
                            task_type=getattr(perception_item, "type", "generic"),
                            strategy=state.get("strategy", "cot"),
                            scenario=scenario,
                            task_id=perception_item.task_id,
                        )
                        self.memory.add_fewshot_to_stm(fewshot, perception_item.task_id)

                        logger.info(f"[ShortTermLearn] ✅ Few-shot stored ({ref_key})")
                        self.perception.log_to_gui(f"[ShortTermLearn] Few-shot stored ({ref_key}) ✅", channel="log")
                    except Exception as e:
                        logger.warning(f"[ShortTermLearn] ⚠️ Few-shot generation failed: {e}")

            # ---------- 5. Run short-term learning for each level ----------
            for level in ("low", "mid"):
                learning_output, correction = self.cognition.learn_short_term(
                    task_goal=perception_item.content,
                    thought=current_thought,
                    action=current_action,
                    result=primary_result,
                    level=level,
                    context=context_schema,
                    task_id=perception_item.task_id,
                    agent_id=self.profile.basic.name,
                    used_reasoner_name=state.get("last_reasoner", "cot"),
                    used_planner_name=state.get("last_planner", "least_to_most"),
                )

                self.perception.log_to_gui(
                    f"[ShortTermLearn] Level={level} output={learning_output}, correction={correction}",
                    channel="thought"
                )
                logger.debug(f"[ShortTermLearn] 📘 Output at level={level}: {learning_output}")

                await handle_learning_output(learning_output)

            # ---------- 6. Summarize reflections ----------
            reflections = []
            for tag in ("planning_reflection", "reasoning_reflection"):
                ref_data = learning_output.get(tag)
                if ref_data:
                    reflections.append(
                        f"[{tag}]\nIssue: {ref_data['issue']}\nSuggestion: {ref_data['suggestion']}"
                    )
            state["last_reflection"] = "\n\n".join(reflections)

            # ---------- 7. Finalize ----------
            self.perception.log_to_gui("[ShortTermLearn] 🏁 End short-term learning", channel="log")
            logger.info("[ShortTermLearn] ✅ Completed for task_id=%s", perception_item.task_id)

            return state

        # ------------------------ META-STRATEGY TUNING -----------------------
        async def meta_tuning(state: Dict[str, Any]):
            # Log the start of meta-tuning to the GUI
            self.perception.log_to_gui("[MetaTuning] Start", channel="log")

            # Determine success from action result
            action_success = state["action_result"]["primary"].get("success", False)

            # Assign rewards based on success
            planner_reward = 1.0 if action_success else -1.0
            reasoner_reward = 1.0 if action_success else -1.0

            try:
                # Update internal meta-strategy based on recent performance
                self.cognition.update_meta_strategy(
                    planner_name=getattr(self.cognition, "_last_planner", "default_planner"),
                    planner_reward=planner_reward,
                    reasoner_name=getattr(self.cognition, "_last_strategy", "default_reasoner"),
                    reasoner_reward=reasoner_reward,
                    reflection_meta={"steps": state.get("intermediate_steps", [])},
                )
                logger.info(
                    "[MetaTuning] Updated planner/reasoner weights (reasoner_reward=%.1f, planner_reward=%.1f)",
                    reasoner_reward, planner_reward
                )
            except Exception as error:
                logger.error("[MetaTuning] Failed to update meta strategy: %s", error)

            # Log the end of meta-tuning to the GUI
            self.perception.log_to_gui("[MetaTuning] End", channel="log")

            return state

        # ----------------------- REFLECTION EVOLVE --------------------------
        async def long_term_learn(state: Dict[str, Any]):
            # if self.task_counter < 2:
            #     return {}
            # self.task_counter = 0

            """Drain reflection pool → long-term learning → procedural memory store/scenario memory store."""
            self.perception.log_to_gui("[LongTermLearn] start", channel="log")

            # Retrieve and clear the short-term memory buffer
            short_term_memory = self.memory.drain_short_term_memory()
            if not short_term_memory:
                # If no memory to process, exit early
                return state

            # Extract perception item metadata
            perception_item = state["perception_item"]

            # Prepare episodes for long-term learning
            episodes = [record for record in short_term_memory]

            # Perform long-term learning using the cognitive model
            ltm_out = self.cognition.learn_long_term(
                episodes=episodes,
                task_id=perception_item.task_id,
                agent_id=self.profile.basic.name,
            )

            # Attempt to store learned procedures into procedural memory
            try:
                self.memory.add_to_procedural(ltm_out)
                logger.info("[LongTermLearn] ✅ %d procedural steps stored", len(ltm_out))
            except Exception as e:
                logger.error("[LongTermLearn] storing procedure failed: %s", e)

            logger.info("[LongTermLearn] %d reflections migrated to LTM", len(episodes))
            self.perception.log_to_gui("[LongTermLearn] end", channel="log")

            return state

        # --------------------------- DECISION -------------------------------
        async def decision(state: Dict[str, Any]):
            """
            Make a decision based on the current task state.

            This includes checking whether the task should be marked as 'done',
            logging metrics, and updating loop count and task status.
            """

            task_id = state["perception_item"].task_id

            self.perception.log_to_gui("[Decision] start", channel="log")

            updates = {}

            # Increment loop count
            loop_cnt = state.get("loop_count", 0) + 1
            updates["loop_count"] = loop_cnt

            # Determine if the task is done based on various criteria
            done_due_to_loops = loop_cnt > self.max_loops
            done_due_to_planner = not state.get("planned_subtasks")
            explicit_done = state.get("status") == "done"

            is_done = done_due_to_loops or done_due_to_planner or explicit_done

            if is_done:
                try:
                    # Mark task as completed in memory
                    self.memory.complete_task(task_id)

                    # Save current world model state
                    self.world_model.save_checkpoint()

                    # Retrieve experiment metrics
                    em = state.get("experiment_metrics", {})
                    plan_steps = em.get("plan_step_count", 0)
                    exec_steps = em.get("executed_action_count", 0)
                    tool_calls = em.get("tool_calls", 0)
                    tool_succ = em.get("_tool_succ", 0)

                    # Calculate additional metrics
                    em["latency_sec"] = time.time() - em.get("start_time", time.time())
                    em["success_rate"] = 1.0 if state.get("action_result", {}).get("primary", {}).get("success",
                                                                                                      False) else 0.0

                    predicted = state.get("perceive_predicted_states", {}).get(state.get("decision_step", ""), {})
                    actual = state.get("world_state", {})
                    em["predicted_state_match"] = 1.0 if predicted == actual else 0.0

                    em["expected_step_accuracy"] = exec_steps / plan_steps if plan_steps else 0.0
                    em["progress_rate"] = exec_steps / plan_steps if plan_steps else 0.0
                    em["tool_grounding_accuracy"] = tool_succ / tool_calls if tool_calls else 0.0

                    # Finalize and save experiment metrics
                    self.experiment_logger.finalise_metrics(task_id)
                    self.experiment_logger.save(parquet=True, incremental=False)

                    logger.info("[Decision] Task finished. Checkpoint saved.")

                except Exception as e:
                    logger.error("[Decision] checkpoint error: %s", e)

                updates["status"] = "done"
            else:
                updates["status"] = "continue"

            # Update state with computed changes
            state.update(updates)

            self.perception.log_to_gui(f"[Decision] end → status={state['status']}", channel="thought")

            return state

        # -------------------------- GRAPH WIRING -----------------------------
        graph.add_node("initialize", initialize)
        graph.add_node("infer_scenario", infer_scenario)
        graph.add_node("route_msg_role", route_msg_role)
        graph.add_node("skip_perceive", skip_perceive)
        graph.add_node("update_profile", update_profile)
        graph.add_node("perceive", perceive)
        graph.add_node("enrich_meta", enrich_meta)
        graph.add_node("query_memory", query_memory)
        graph.add_node("planning", planning)
        graph.add_node("route_subtask", route_subtask)

        graph.add_node("tool_use", tool_use)
        graph.add_node("deep_reasoning", deep_reasoning)
        graph.add_node("primitive_reasoning", primitive_reasoning)

        graph.add_node("assemble", assemble)
        graph.add_node("human_review_plan", human_review_plan)

        graph.add_node("execute_action", execute_action)
        graph.add_node("wait_external_feedback", wait_external_feedback)
        graph.add_node("feedback", feedback)
        graph.add_node("short_term_learn", short_term_learn)
        graph.add_node("meta_tuning", meta_tuning)
        graph.add_node("long_term_learn", long_term_learn)
        graph.add_node("decision", decision)

        # Entry & role routing
        graph.set_entry_point("initialize")
        graph.add_edge("initialize", "route_msg_role")
        graph.add_conditional_edges(
            "route_msg_role",
            lambda s: s["_route_key"],
            {
                MsgRole.TASK.value: "perceive",
                MsgRole.FEEDBACK.value: "wait_external_feedback",
                MsgRole.PROFILE_ADJUST.value: "update_profile",
            },
        )

        graph.add_edge("perceive", "infer_scenario")
        graph.add_edge("skip_perceive", "infer_scenario")

        # Linear chains from both perception paths
        linear = [
            "infer_scenario",
            "enrich_meta",
            "query_memory",
            "planning",
            "route_subtask",
        ]

        for a, b in zip(linear[:-1], linear[1:]):
            graph.add_edge(a, b)

        graph.add_conditional_edges(
            "route_subtask",
            lambda s: s["status"],
            {
                "tool_use": "tool_use",
                "deep_reasoning": "deep_reasoning",
                "primitive_reasoning": "primitive_reasoning",
                "assemble": "assemble",
                "waiting": "route_subtask",
                "done": "assemble",  # fallback
            },
        )

        # After tool/reasoning → back to route_subtask
        graph.add_edge("tool_use", "route_subtask")
        graph.add_edge("deep_reasoning", "route_subtask")
        graph.add_edge("primitive_reasoning", "route_subtask")

        # After planning done → assemble → action → feedback
        graph.add_edge("assemble", "human_review_plan")
        graph.add_edge("human_review_plan", "execute_action")
        graph.add_edge("execute_action", "wait_external_feedback")
        graph.add_edge("wait_external_feedback", "feedback")
        # graph.add_conditional_edges(
        #     "wait_external_feedback",
        #     lambda s: s.get("status") == "feedback_received",
        #     {True: "feedback",False: "wait_external_feedback"},
        # )
        graph.add_conditional_edges(
            "feedback",
            lambda s: bool(s["action_result"]["primary"].get("success", False)),
            {
                True: "long_term_learn",
                False: "short_term_learn",
            },
        )
        graph.add_edge("short_term_learn", "meta_tuning")
        graph.add_edge("meta_tuning", "long_term_learn")
        graph.add_edge("long_term_learn", "decision")

        graph.add_edge("update_profile", "decision")

        # Loop condition
        graph.add_conditional_edges(
            "decision",
            lambda s: s["status"],
            {
                "continue": "planning",
                "done": END,
            },
        )
        checkpointer = InMemorySaver()
        return graph.compile(checkpointer=checkpointer)