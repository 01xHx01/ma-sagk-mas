
# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import asyncio
import logging
import time
import json
from typing import Annotated
from pydantic import BaseModel, Field

# ========== Third-Party Packages ==========
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import Profile
from src.agents_modules.perception.perception import PerceptionModule
from src.agents_modules.cognition.cognition_base import CognitionBase
from src.agents_modules.cognition.planning import PlanSchema
from src.schemas.context_schema import ContextSchema
from src.schemas.unified import AgentTaskIdentity
from src.agents_modules.memory.memory_base import MemoryModule
from src.schemas.memory_item import MemoryItem, MsgRole
from src.schemas.learning_schema import (
    Reflection,
)
from src.agents_modules.action_system.action_system_base import ActionSystem
from src.agents_modules.world_model.world_model_base import WorldModelBase
from src.prompts.prompt_registry import (
    ENRICH_MEMORY_PROMPT,
)
from src.utils.scenario_registry import ScenarioRegistry

# ===================================================================
#                   Environment & default constants
# ===================================================================
logger = logging.getLogger(__name__)

# ====================== LangGraph AgentState ===================== #
from typing import TypedDict, Any, Dict, List


class AgentState(TypedDict, total=False):
    """TypedDict schema for LangGraph state – one key == one channel.
    Add/extend fields as your graph evolves, but keep **one value per key** rule."
    """
    profile_prompt: str
    input: str
    perception_item: Any
    world_state: Dict[str, Any]
    perceive_predicted_states: Dict[str, Any]
    _route_key: str
    status: str
    loop_count: int
    last_planner: str
    planned_subtasks: List[Dict[str, Any]]
    last_reasoner: str
    detailed_subtasks: List[Dict[str, Any]]
    current_detailed_subtask: Dict[str, Any]
    decision_step: str
    decision_params: Dict[str, Any]
    intermediate_steps: List[Dict[str, Any]]
    memory_context: Dict[str, Any]
    action_result: Dict[str, Any]
    current_subtask: Dict[str, Any]
    current_thought: str

# ================================================================= #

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

def _extract_content(out: Any) -> str:
    return out.content if hasattr(out, "content") else str(out)

def task_feedback(
    feedback: Dict[str, Any],
    *,
    task_id: str,
    agent_id: str,
) -> MemoryItem:
    """Convert structured execution metrics into a MemoryItem for the feedback channel."""
    text_summary = (
        f"Task Success: {feedback.get('success', True)}\n"
        f"Completion Time: {feedback.get('completion_time', 'N/A')} seconds\n"
        f"Resource Cost: {feedback.get('resource_cost', 'N/A')}\n"
        f"Errors: {feedback.get('errors', 'N/A')}\n"
        f"Productivity Score: {feedback.get('productivity_score', 'N/A')}\n"
        f"Safety Violation: {feedback.get('safety_violation', False)}\n"
        f"Batch Success Rate: {feedback.get('batch_success_rate', 1.0)}\n"
        f"Defect Rate: {feedback.get('defect_rate', 0.0)}\n"
        f"Cycle Time: {feedback.get('cycle_time', 100.0)}\n"
        f"Energy Consumption: {feedback.get('energy_consumption', 50.0)}\n"
    )

    mem_item = MemoryItem(
        task_id=task_id,
        agent_id=agent_id,
        type="task_feedback",
        msg_role=MsgRole.FEEDBACK,
        content=text_summary,
        context="execution_feedback",
        status="success" if feedback.get("success", True) else "failed",
        meta=feedback,
        ts=time.time(),
    )  # type: ignore
    return mem_item

# ========== MetaScoreSchema for parsing LLM JSON output ==========
class MetaScoreSchema(BaseModel):
    redundancy: float = Field(default=0.0, ge=0.0, le=1.0)
    scarcity: float = Field(default=1.0, ge=0.0, le=1.0)
    transfer: float = Field(default=1.0, ge=0.0, le=1.0)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    relevance: float = Field(default=0.5, ge=0.0, le=1.0)
    entities: List[str] = Field(default_factory=list)
    intent: str = Field(default="")

# ========== enrich_method function ==========
def enrich_method(
    state: Dict[str, Any],
    llm: Any = None,
    stm=None,
    agent_profile=None,
    world_state=None,
    task_context=None
):
    """
    Enrich a perception_item by predicting meta-fields using LLM first, with a fallback heuristic.
    """
    mi = state.get("perception_item")
    if not mi:
        logger.warning("[Enrich Node] No perception_item found, skipping enrichment.")
        return state

    meta = mi.meta

    # Query STM for similar items
    num_similars = 0
    avg_score = 0.0

    if stm and getattr(stm, "use_vectors", False) and getattr(stm, "index", None):
        try:
            similar_items = stm.query(mi.content, k=5)
            scores = [item["score"] for item in similar_items]
            num_similars = len(similar_items)
            avg_score = sum(scores) / max(num_similars, 1)
            avg_score = max(0.0, min(avg_score, 1.0))
            logger.info(f"[Enrich Node] STM similar items: {num_similars}, avg score: {avg_score:.3f}")
        except Exception as e:
            logger.error(f"[Enrich Node] STM query error: {e}", exc_info=True)

    # Build context block
    context_block = {
        "task_context": task_context or "",
        "agent_profile": agent_profile.to_dict() if agent_profile else {},
        "world_state": world_state or {},
    }

    llm_success = False

    if llm:
        try:
            base_parser = PydanticOutputParser(pydantic_object=MetaScoreSchema)
            parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm)
            prompt = PromptTemplate(
                template=ENRICH_MEMORY_PROMPT,
                input_variables=[
                    "content",
                    "num_similars",
                    "avg_score",
                    "task_context",
                    "agent_profile",
                    "world_state"
                ],
                partial_variables={"format_instructions": parser.get_format_instructions()},
            )
            formatted_prompt = prompt.format(
                content=mi.content,
                num_similars=num_similars,
                avg_score=avg_score,
                task_context=context_block["task_context"],
                agent_profile=context_block["agent_profile"],
                world_state=context_block["world_state"],
            )

            raw_output = llm.invoke(formatted_prompt)
            logger.debug(f"[Enrich Node] Raw LLM output: {_extract_content(raw_output)[:500]}...")
            parsed = parser.parse(_extract_content(raw_output))

            meta.update(parsed.model_dump())
            llm_success = True
            logger.info("[Enrich Node] ✅ Meta fields set from LLM.")
        except Exception as e:
            logger.warning(f"[Enrich Node] ⚠️ LLM enrichment failed: {e}", exc_info=True)

    # ---------- Fallback heuristic logic ----------
    if not llm_success:
        redundancy = avg_score
        scarcity = 1.0 - redundancy
        transfer = 0.8 if any(kw in mi.content.lower() for kw in ["summary", "strategy", "principle", "pattern"]) else 1.0
        importance = 0.9 if any(kw in mi.content.lower() for kw in ["error", "failure", "critical", "milestone", "stop"]) else 0.5
        relevance = 0.9 if mi.meta.get("task_id") == mi.task_id else 0.5
        entities = mi.meta.get("entities", [])
        intent = mi.meta.get("intent", "")

        meta.update({
            "redundancy": redundancy,
            "scarcity": scarcity,
            "transfer": transfer,
            "importance": importance,
            "relevance": relevance,
            "entities": entities,
            "intent": intent
        })
        logger.info("[Enrich Node] ✅ Meta fields set from fallback heuristic.")

    # Update scores
    mi.update_item_scores()
    state["perception_item"] = mi

    logger.debug(f"[Enrich Node] Final meta: {meta}")
    logger.info(f"[Enrich Node] Updated scores: "
                f"quality={mi.quality_score}, value={mi.value_score}, "
                f"relevance={mi.relevance_score}, forget={mi.forget_score}, retain={mi.retain_score}")

    return state

# ===================================================================
#                             CLASS: GeneralAgent
# ===================================================================
class GeneralAgent:
    """Comprehensive merged agent (Step 6)."""

    # ------------------------------ INIT ------------------------------
    def __init__(
        self,
        profile: Profile,
        environment_layout: dict,
        *,
        launch_gui: bool = True,
        llm_temperature: float = 0.0,
        max_loops: int = 20,
        perception: PerceptionModule = None,
        memory: MemoryModule = None,
        cognition: CognitionBase = None,
        action_sys: ActionSystem = None,
        world_model: WorldModelBase = None,
    ) -> None:
        self.input_queue: "asyncio.Queue[dict[str, Any]]" = asyncio.Queue()
        # LLMs
        self.llm = ChatOpenAI(model="gpt-4o", temperature=llm_temperature)
        self.aux_llm = ChatOpenAI(model="gpt-4o-mini", temperature=llm_temperature)
        #self.aux_llm = DeepSeekLLM()

        # Core modules
        self.profile = profile
        self.perception = perception or PerceptionModule(
            name=f"{profile.basic.name}_perception",
            launch_gui=launch_gui,
            input_queue=self.input_queue,
            main_loop=asyncio.get_running_loop(),
        )
        self.memory = memory or MemoryModule(profile=profile, llm=self.llm, use_vectors=True)
        self.cognition = cognition or CognitionBase(llm=self.llm, profile=profile)
        self.world_model = world_model or WorldModelBase(
            profile,
            self.llm,
            environment_layout,
            llm_transition_extraction = True,
        )

        try:
            self.world_model.initialize()
            logger.info("[GeneralAgent] WorldModel initialization completed ✅")
        except Exception as e:
            logger.exception("[GeneralAgent] WorldModel.initialize 失败: %s", e)

        # Action system
        self.action_sys = action_sys or ActionSystem()
        self.action_sys.action_registry = self.action_sys.create_actions_from_capabilities(
            profile.basic.capabilities
        )

        # Scenario canonical
        self.registry = ScenarioRegistry(llm=self.aux_llm)

        # Termination settings
        self.max_loops = max_loops

        self.graph = self.build_graph()

    # ===============================================================
    #                         GRAPH BUILDER
    # ===============================================================
    def build_graph(self):
        graph = StateGraph(AgentState)

        # --------------------------- INITIALIZE ---------------------------
        async def initialize(state: Dict[str, Any]):
            self.perception.log_to_gui("[Initialize] start", channel="process")

            # ~~~~~~ Initialize World Model ~~~~~~
            ws = await self.world_model.export_current_state()
            updates = {
                "profile_prompt": self.profile.build_system_prompt(),
                "world_state": ws,
                "loop_count": 0,
                "status": "initialized",
            }

            state.update(updates)

            self.perception.log_to_gui(f"[Initialize] Agent Profile:{updates['profile_prompt']}", channel="process")
            self.perception.log_to_gui(f"[Initialize] Current World State: {ws}", channel="process")
            self.perception.log_to_gui("[Initialize] end", channel="process")
            return updates

        # --------------------------- ROUTER -------------------------------
        def route_msg_role(state: Dict[str, Any]):
            self.perception.log_to_gui("[Router] dispatching", channel="process")
            mi = state.get("perception_item")
            if mi is None:
                role = MsgRole.TASK.value
            else:
                role = mi.msg_role.value

            self.perception.log_to_gui(f"[Router] Message role: {role}", channel="process")
            return {"_route_key": role}

        # --------------------------- SKIP-PERCEIVE ------------------------
        async def skip_perceive(state: Dict[str, Any]):
            self.perception.log_to_gui("[SkipPerceive] start", channel="process")

            mi: MemoryItem = state["perception_item"]
            self.perception.log_to_gui(f"[SkipPerceive] Perceive: {mi.content}", channel="process")
            logger.info("[SkipPerceive] msg_role=%s", mi.msg_role)

            # Ensure a working-memory session
            self.memory.start_task(mi.task_id or "task_unknown")

            # Update memories
            self.memory.add_perception(mi.task_id or "task_unknown", mi)

            # World-model update & prediction
            w_state = await self.world_model.update_state(mi)
            preds: Dict[str, Any] = {}
            for act in self.action_sys.action_registry:
                p = self.world_model.transition_model.predict_fuzzy(
                    current_state=self.world_model.state_model.state,
                    action_query=act,
                    top_k = 1
                )
                if p is None:
                    logger.info(f"[Perceive] predict_fuzzy returned None for action '{act}'")
                    continue
                preds[act] = p.model_dump(exclude_none=True)

            updates = {
                "input": mi.content,
                "world_state": w_state,
                "perceive_predicted_states": preds,
            }
            self.perception.log_to_gui("[SkipPerceive] end", channel="process")
            return updates

        # --------------------------- UPDATE PROFILE ------------------------
        async def update_profile(state: Dict[str, Any]):
            self.perception.log_to_gui("[ProfileΔ] start", channel="process")
            mi: MemoryItem = state["perception_item"]
            delta = mi.meta.get("profile_delta", {}) if mi.meta else {}
            if delta:
                logger.info("[ProfileΔ] Applying: %s", delta)
                self.profile.merge(Profile(**delta))
            self.perception.log_to_gui("[ProfileΔ] end", channel="process")
            return {"status": "done"}

        # --------------------------- PERCEIVE ------------------------------
        async def perceive(state: Dict[str, Any]):
            raw_inp = state.get("input", "")
            self.perception.log_to_gui(f"[Perceive] start {raw_inp}", channel="process")
            result = self.perception(raw_inp)
            mi: MemoryItem = result["events"][0]

            # Working-memory session
            self.memory.start_task(mi.task_id)
            self.memory.add_perception(mi.task_id, mi)

            w_state = await self.world_model.update_state(mi)

            preds: Dict[str, Any] = {}
            for act in self.action_sys.action_registry:
                p = self.world_model.transition_model.predict_fuzzy(
                    current_state=self.world_model.state_model.state,
                    action_query=act,
                    top_k = 1
                )
                if p is None:
                    logger.info(f"[Perceive] predict_fuzzy returned None for action '{act}'")
                    continue
                preds[act] = p.model_dump(exclude_none=True)

            updates = {
                "perception_item": mi,
                "world_state": w_state,
                "perceive_predicted_states": preds,
            }
            self.perception.log_to_gui("[Perceive] end", channel="process")
            return updates

        # --------------------------- INFER SCENARIO ---------------------------
        async def infer_scenario(state: Dict[str, Any]):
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
            self.perception.log_to_gui(f"[Scenario] Inferred: {scenario_label}", channel="process")
            return state

        # --------------------------- ENRICH META ---------------------------
        async def enrich_meta(state: Dict[str, Any]):
            self.perception.log_to_gui("[EnrichMeta] start", channel="process")
            w_state = await self.world_model.export_current_state()
            self.perception.log_to_gui("[EnrichMeta] end", channel="process")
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
            task_id = state["perception_item"].task_id
            self.perception.log_to_gui(f"[QueryMemory] start for task {task_id}", channel="process")

            wm_history = self.memory.get_working_memory_history(
                task_id, last_n=6, as_list=False
            )
            self.perception.log_to_gui(f"[QueryMemory] Working memory slices: {wm_history}", channel="process")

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
                    channel="process")

                semantical_memory = self.memory.query_semantic_qdrant(q,1)
                for sm in semantical_memory:
                    self.memory.add_scratch(
                        task_id,
                        f"Related semantical memory for current task: {sm}"
                    )
                self.perception.log_to_gui(
                    f"[QueryMemory] Semantic Memory{semantical_memory}",
                    channel="process")

                scenario_memory = self.memory.query_scenario_learning(q,1)
                for scm in scenario_memory:
                    self.memory.add_scratch(
                        task_id,
                        f"Related scenario memory for current task: {scm}"
                    )
                self.perception.log_to_gui(
                    f"[QueryMemory] Scenario Memory{scenario_memory}",
                    channel="process")

                procedure_memory = self.memory.query_procedure(q,1)
                for pm in procedure_memory:
                    self.memory.add_scratch(
                        task_id,
                        f"Related procedure for curren task:{pm}"
                    )
                self.perception.log_to_gui(
                    f"[QueryMemory] Procedure Memory{procedure_memory}",
                    channel="process")

                recommendations = self.memory.recommend_next_procedures("default")
                for rec in recommendations:
                    self.memory.add_scratch(
                        task_id,
                        f"Recommendations for current task {rec}"
                    )
                self.perception.log_to_gui(
                    f"[QueryMemory] Recommendations{recommendations}",
                    channel="process")

                mem_ctx.update({
                    "semantic": semantical_memory,
                    "scenario": scenario_memory,
                    "procedure": procedure_memory,
                    "short_term": short_term_memory,
                    "recommendations": recommendations,
                })

            state.update({"memory_context": mem_ctx})

            self.perception.log_to_gui("[QueryMemory] end", channel="process")
            return state

        # --------------------------- PLANNING ------------------------------
        async def planning(state: Dict[str, Any]):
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
                                       channel="process")

            mem_ctx: MemoryContext = state.get("memory_context", {})
            mem_ctx["fewshots"] = fewshots_prompt

            predicted_paths = None
            query_similar_transitions = None

            try:
                sim = self.world_model.transition_model.query_by_semantics(query=goal, top_k=3) or []
                sim_list = [f"{r['action']}:{r['src']}->{r['node_id']}" for r in sim]
                mem_ctx["wm_query_similar_transitions"] = sim_list
                self.perception.log_to_gui(
                    f"[Planning] WM similar transitions: {query_similar_transitions}", channel="process"
                )
                predicted_paths = self.world_model.transition_model.query_paths_bfs_fuzzy(
                    self.world_model.state_model.state,
                )
                path_list = []
                for pth in predicted_paths:
                    path_list.append(" | ".join(f"{s}->{d}:{a}" for s, d, a, _ in pth))
                mem_ctx["wm_predicted_paths"] = path_list
                self.perception.log_to_gui(
                    f"[Planning] WM path candidates: {predicted_paths}", channel="process"
                )
            except Exception as e:
                self.perception.log_to_gui(
                    f"[Planning] WM path query failed: {e}", channel="process"
                )

            self.perception.log_to_gui(f"[Planning] start for task {task_id}",
                                       channel="process")

            ctx = dict(
                memory_context=state.get("memory_context", {}),
                predicted_states=state.get("perceive_predicted_states", {}),
            )
            planner_name, subtasks = self.cognition.plan(
                goal=goal,
                scenario=state.get("scenario", "default"),
                context=ctx,
                action_registry=self.action_sys.action_registry,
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
                channel="process"
            )

            state.update({
                "memory_context": mem_ctx,
                "last_planner": planner_name,
                "planned_subtasks": subtasks,
                "status": "continue" if subtasks else "done",
            })
            self.perception.log_to_gui("[Planning] end", channel="process")
            return state

        # --------------------------- REASONING -----------------------------
        async def reasoning(state: Dict[str, Any]):
            available_steps = list(self.action_sys.action_registry.keys()) if self.action_sys.action_registry else []
            steps_block = "\n".join(f"- {step}" for step in available_steps) or "- (no actions)"

            task_id = state["perception_item"].task_id
            self.perception.log_to_gui(
                f"[Reasoning] start for task {task_id}",
                channel="process"
            )

            if not state.get("planned_subtasks"):
                state["status"] = "done"
                return state

            subtask = state["planned_subtasks"].pop(0)
            self.memory.add_scratch(
                task_id,
                f"Reasoning for Current subtask: {subtask}"
            )
            self.perception.log_to_gui(
                f"[Reasoning] Current subtask {subtask}",
                channel="process"
            )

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
                channel="process"
            )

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

            full_ctx = {
                "few_shots": fewshots,
                "external": {
                    "overall_goal": state["perception_item"].content,
                    "prompt": "Validate whether subtask parameters are complete, if not, reason step by step to refine.",
                    "available_steps": f"Choose the action `step` strictly from {steps_block}, DO NOT invent new steps.",
                },
                "last_reflection": state.get("last_reflection", []),
                "context_snips": context_snips
            }
            res = self.cognition.reason(
                state.get("scenario", "default"),
                subtask.get("description", str(subtask)),
                full_ctx,
                PlanSchema,
            )

            # write WM dialogue & scratch
            self.memory.add_dialogue(
                state["perception_item"].task_id,
                role = "system",
                content = f"Choosen reasoning strategy: {res['strategy']}",
            )
            self.perception.log_to_gui(
                f"Choosen reasoning strategy: {res['strategy']}",
                channel="process"
            )

            self.memory.add_dialogue(
                state["perception_item"].task_id,
                role="assistant",
                content=f"Thought: {res['thought']} — Decision: {res['decision']}",
            )
            self.perception.log_to_gui(
                f"Thought: {res['thought']} — Decision: {res['decision']}",
                channel="process"
            )

            plan_schema_dict = res["decision"]
            detailed_subtasks = (
                plan_schema_dict["subtasks"]
                if plan_schema_dict and "subtasks" in plan_schema_dict
                else [{"step": subtask["step"], "params": subtask.get("params", {})}]
            )

            existing_intermediate_steps = state.get("intermediate_steps", [])
            existing_intermediate_steps.append({
                "thought": res["thought"],
                "decision": res["decision"],
                "last_reasoner": res["strategy"],
                "subtask": subtask,
            })

            updates = {
                "current_subtask": subtask,
                "last_reasoner": res["strategy"],
                "current_thought": res["thought"],
                "decision": res["decision"],
                "detailed_subtasks": detailed_subtasks,
                "intermediate_steps": existing_intermediate_steps,
                "status": "continue_detailed",
            }

            state.update(updates)

            self.perception.log_to_gui("[Reasoning] end", channel="process")
            return state

        def detailed_route(state: Dict[str, Any]):
            self.perception.log_to_gui("[DetailedRoute] start", channel="process")
            ds = state.get("detailed_subtasks", [])
            if not ds:
                state.update({"status": "done_detailed"})
                self.perception.log_to_gui("[DetailedRoute] no more detailed subtasks", channel="process")
                return state

            sub = ds.pop(0)

            updates = {
                "detailed_subtasks": ds,
                "current_subtask":   sub,
                "decision_step": sub["step"],
                "decision_params": sub.get("params", {}),
                "status": "continue_detailed",
            }

            self.perception.log_to_gui(f"[DetailedRoute] next step: {sub}", channel="process")
            return updates

        # --------------------------- EXECUTE ACTION ------------------------
        async def execute_action(state: Dict[str, Any]):
            self.perception.log_to_gui(
                "[ExecuteAction] start",
                channel="process"
            )

            step = state.get("decision_step")
            params = state.get("decision_params", {})

            if not step:
                state["action_result"] = {"primary": {"success": True}}
                return state

            prev_state = state.get("world_state")
            primary = self.action_sys.execute_action(step, params)
            state["action_result"] = {"primary": primary}
            success = primary.get("success", False)
            if success and prev_state:
                predicted = state.get("perceive_predicted_states", {}).get(step)
                if predicted is not None:
                    nxt_dict = predicted.model_dump() if hasattr(predicted, "model_dump") else predicted
                    try:
                        await self.world_model.update_transitions(
                            single=(prev_state, step, nxt_dict, 1.0, 1.0),
                            full_mode=False,
                        )
                        state["world_state"] = nxt_dict
                        self.perception.log_to_gui(
                            f"[ExecuteAction] Transition updated via WM.update_transitions", channel="process"
                        )
                    except Exception as e:
                        logger.warning("[ExecuteAction] update_transitions failed: %s", e)

            self.perception.log_to_gui(
                f"[ExecuteAction] {step} end → success={success}",
                channel="process"
            )
            return {"action_result": {"primary": primary}}

        # --------------------------- FEEDBACK ---------------------------- #
        async def feedback(state: Dict[str, Any]):
            self.perception.log_to_gui(
                "[Feedback] start",
                channel="process"
            )

            primary = state["action_result"]["primary"]
            feedback_dict = {
                "success": primary.get("success"),
                "completion_time": primary.get("time_cost"),
                "resource_cost": primary.get("resource_cost"),
                "errors": primary.get("error"),
                "productivity_score": primary.get("score"),
            }
            self.perception.log_to_gui(
                f"[Feedback] Feedback: {feedback_dict}",
                channel="process"
            )

            fb_item = task_feedback(
                feedback=feedback_dict,
                task_id=state["perception_item"].task_id,
                agent_id=self.profile.basic.name,
            )
            fb_item.msg_role = MsgRole.FEEDBACK
            self.memory.add_perception(fb_item.task_id, fb_item)
            self.memory.add_to_stm(fb_item)

            raw_mem_ctx = state.get("memory_context", {})
            scenario_value = state.get("scenario", "default")
            if isinstance(scenario_value, dict):
                scenario_value = scenario_value.get("answer", "default")

            raw_mem_ctx["scenario"] = scenario_value
            cleaned_mem_ctx: Dict[str, list] = {}
            for key, val in raw_mem_ctx.items():
                # Wrap non-list in list
                if not isinstance(val, list):
                    items = [val]
                else:
                    items = val
                # Convert all items to strings
                str_items: list = []
                for item in items:
                    if isinstance(item, str):
                        str_items.append(item)
                    else:
                        try:
                            str_items.append(json.dumps(item, ensure_ascii=False))
                        except Exception:
                            str_items.append(str(item))
                cleaned_mem_ctx[key] = str_items

            identity = AgentTaskIdentity(
                agent_id=self.profile.basic.name,
                task_id=fb_item.task_id,
                task_type="generic",
                scenario=scenario_value,
            )
            schema = ContextSchema(
                identity=identity,
                memory_context=cleaned_mem_ctx,
            )
            self.cognition.learn_task_feedback(
                feedback=feedback_dict,
                context=schema,
                agent_id=self.profile.basic.name,
                reasoner_name=state.get("last_reasoner", "default"),
                planner_name=state.get("last_planner", "default"),
            )
            self.perception.log_to_gui("[Feedback] end", channel="process")
            return {}

        # --------------------------- SHORT-TERM LEARN -----------------------
        async def short_term_learn(state: Dict[str, Any]):
            """
            Run short-term learning based on the current reasoning cycle.
            Includes reflection, correction, and few-shot generation.
            """
            self.perception.log_to_gui("[ShortTermLearn] 🚀 Start short-term learning", channel="process")

            # ---------- 1. State unpack ----------
            mi = state["perception_item"]
            action_full = dict(state["current_subtask"], result=state["action_result"]["primary"])
            ctx = state.get("memory_context", {}).copy()
            for k in ["scenario", "fewshots", "wm_query_similar_transitions", "wm_predicted_paths"]:
                if k in ctx and not isinstance(ctx[k], list):
                    ctx[k] = [ctx[k]]

            # ---------- 2. Fix scenario ----------
            scenario = ctx.get("scenario", "default")
            if isinstance(scenario, dict):
                scenario = scenario.get("answer", "default")
            elif isinstance(scenario, str):
                scenario = [scenario]
            ctx["scenario"] = scenario if isinstance(scenario, list) else [str(scenario)]

            # ---------- 3. Fix procedure list ----------
            raw_procedure = ctx.get("procedure", [])
            ctx["procedure"] = [
                item["text"] if isinstance(item, dict) and "text" in item else str(item)
                for item in raw_procedure
            ]

            # ---------- 4. Fix wm_history ----------
            wm_history = ctx.get("wm_history")
            ctx["wm_history"] = [wm_history] if isinstance(wm_history, str) else wm_history or []

            # ---------- 5. Reasoning chain extraction ----------
            reasoning_chain = [
                s["thought"].final_answer if hasattr(s["thought"], "final_answer") else str(s["thought"])
                for s in state.get("intermediate_steps", [])
            ]

            # ---------- 6. Build context ----------
            identity = AgentTaskIdentity(
                agent_id=self.profile.basic.name,
                task_id=mi.task_id,
                task_type=getattr(mi, "type", "generic"),
                scenario=state.get("scenario", "default"),
            )

            ctx_schema = ContextSchema(
                identity=identity,
                memory_context=ctx,
                predicted_states=state.get("predicted_states", {}),
                current_subtask=state.get("current_subtask", {}),
                reasoning_chain=reasoning_chain,
            )

            # ---------- 7. Learning output handler ----------
            async def _handle_learning_output(learning_out: dict):
                # -- 7.1 World Model Updates --
                for payload in learning_out.get("wm_update", []) or []:
                    try:
                        await self.world_model.correct_model(payload)
                        logger.info("[ShortTermLearn] ✅ World model updated")
                    except Exception as e:
                        logger.error(f"[ShortTermLearn] ❌ WM update failed: {e}")

                # -- 7.2 Few-shot Generation from Reflections --
                def _mk_reflection(src, tgt_label):
                    return Reflection(
                        level="mid",
                        target="strategy",
                        details=src["issue"],
                        suggestion=src["suggestion"],
                        update_target=tgt_label,
                    )

                for key, tgt in (
                        ("reasoning_reflection", "reasoner"),
                        ("planning_reflection", "planner")
                ):
                    ref_dict = learning_out.get(key)
                    if not ref_dict:
                        continue

                    try:
                        reflection = _mk_reflection(ref_dict, tgt)
                        fewshot = self.cognition.convert_reflection_to_fewshot(
                            reflection=reflection,
                            task_type=getattr(mi, "type", "generic"),
                            strategy=state.get("strategy", "cot"),
                            scenario=scenario,
                            task_id=mi.task_id,
                        )
                        self.memory.add_fewshot_to_stm(fewshot, mi.task_id)

                        logger.info(f"[ShortTermLearn] ✅ Few-shot stored ({key})")
                        self.perception.log_to_gui(
                            f"[ShortTermLearn] Few-shot stored ({key}) ✅",
                            channel="process"
                        )
                    except Exception as e:
                        logger.warning(f"[ShortTermLearn] ⚠️ Few-shot generation failed: {e}")

            # ---------- 8. Run short-term learning (multi-level) ----------
            for level in ("low", "mid"):
                out, correction = self.cognition.learn_short_term(
                    task_goal=mi.content,
                    thought=state["current_thought"],
                    action=action_full,
                    result=state["action_result"]["primary"],
                    level=level,
                    context=ctx_schema,
                    task_id=mi.task_id,
                    agent_id=self.profile.basic.name,
                    used_reasoner_name=state.get("last_reasoner", "cot"),
                    used_planner_name=state.get("last_planner", "least_to_most"),
                )

                self.perception.log_to_gui(
                    f"[ShortTermLearn] level={level} output={out}, correction={correction}",
                    channel="process"
                )
                logger.debug(f"[ShortTermLearn] 📘 Output at level={level}: {out}")
                await _handle_learning_output(out)

            # ---------- 9. Reflection summary ----------
            ref_parts = []
            for tag in ("planning_reflection", "reasoning_reflection"):
                refs = out.get(tag)
                if refs:
                    ref_parts.append(f"[{tag}]\nIssue: {refs['issue']}\nSuggestion: {refs['suggestion']}")
            state["last_reflection"] = "\n\n".join(ref_parts)

            # ---------- 10. Finalize ----------
            self.perception.log_to_gui("[ShortTermLearn] 🏁 End short-term learning", channel="process")
            logger.info("[ShortTermLearn] ✅ Completed for task_id=%s", mi.task_id)

            return state

        # ------------------------ META-STRATEGY TUNING -----------------------
        async def meta_tuning(state: Dict[str, Any]):
            self.perception.log_to_gui("[MetaTuning] start", channel="process")
            success = state["action_result"]["primary"].get("success", False)
            reward_r = 1.0 if success else -1.0
            reward_p = 1.0 if success else -1.0

            try:
                self.cognition.update_meta_strategy(
                    planner_name=getattr(
                        self.cognition, "_last_planner", "default_planner"
                    ),
                    planner_reward=reward_p,
                    reasoner_name=getattr(
                        self.cognition, "_last_strategy", "default_reasoner"
                    ),
                    reasoner_reward=reward_r,
                    reflection_meta={"steps": state.get("intermediate_steps", [])},
                )
                logger.info(
                    "[MetaTuning] Planner/Reasoner weights updated (r=%.1f,p=%.1f)", reward_r, reward_p
                )
            except Exception as e:
                logger.error("[MetaTuning] update_meta_strategy failed: %s", e)

            self.perception.log_to_gui("[MetaTuning] end", channel="process")
            return state

        # ----------------------- REFLECTION EVOLVE --------------------------
        async def long_term_learn(state: Dict[str, Any]):
            """Drain reflection pool → long-term learning → procedural memory store."""
            self.perception.log_to_gui("[LongTermLearn] start", channel="process")
            short_term_memory = self.memory.drain_short_term_memory()
            if not short_term_memory:
                return state

            mi = state["perception_item"]
            episodes = [r for r in short_term_memory]
            ltm_out = self.cognition.learn_long_term(
                episodes=episodes,
                task_id=mi.task_id,
                agent_id=self.profile.basic.name,
            )

            try:
                self.memory.add_to_procedural(ltm_out)
                logger.info("[LongTermLearn] ✅ %d procedural steps stored", len(ltm_out))
            except Exception as e:
                logger.error("[LongTermLearn] storing procedure failed: %s", e)

            logger.info("[LongTermLearn] %d reflections migrated to LTM", len(short_term_memory))
            self.perception.log_to_gui("[LongTermLearn] end", channel="process")
            return state

        # --------------------------- DECISION -------------------------------
        async def decision(state: Dict[str, Any]):
            self.perception.log_to_gui("[Decision] start", channel="process")

            updates = {}

            if state.get("status") == "continue_detailed":
                updates["status"] = "continue_detailed"
                self.perception.log_to_gui("[Decision] continue_detailed → Continue to refine the subtask cycle", channel="process")
                state.update(updates)
                return state

            loop_cnt = state.get("loop_count", 0) + 1
            updates["loop_count"] = loop_cnt

            done_due_to_loops = loop_cnt > self.max_loops
            done_due_to_planner = not state.get("planned_subtasks")
            done_due_to_reasoner = not state.get("detailed_subtasks")
            done_due_to_reasoner_and_planner = done_due_to_reasoner and done_due_to_planner
            explicit_done = state.get("status") == "done"
            is_done = done_due_to_loops or done_due_to_reasoner_and_planner or explicit_done

            if is_done:
                try:
                    self.memory.complete_task(state["perception_item"].task_id)
                    await self.world_model.save_checkpoint()
                    logger.info("[Decision] Task finished. Checkpoint saved.")
                except Exception as e:
                    logger.error("[Decision] checkpoint error: %s", e)
                updates["status"] = "done"
            else:
                updates["status"] = "continue"

            state.update(updates)
            self.perception.log_to_gui(f"[Decision] end → status={state['status']}", channel="process")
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
        graph.add_node("reasoning", reasoning)
        graph.add_node("detailed_route", detailed_route)
        graph.add_node("execute_action", execute_action)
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
                MsgRole.FEEDBACK.value: "skip_perceive",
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
            "reasoning",
            "detailed_route",
        ]

        for a, b in zip(linear[:-1], linear[1:]):
            graph.add_edge(a, b)

        graph.add_conditional_edges(  # >>> MOD
            "detailed_route",
            lambda s: s["status"],
            {
                "continue_detailed": "reasoning",
                "done_detailed": "execute_action",
            },
        )

        graph.add_edge("execute_action", "feedback")
        graph.add_edge("feedback", "short_term_learn")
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

        return graph.compile()