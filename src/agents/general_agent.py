"""
@File: general_agent$.py
@Author: 10045
@Date: 2025/6/26
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import asyncio
import logging
import os
import time
import json
from typing import Dict, Any, List, Annotated
from pydantic import BaseModel, Field, ValidationError

# ========== Third-Party Packages ==========
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import Profile
from src.agents_modules.perception.perception import PerceptionModule
from src.agents_modules.cognition.cognition_base import CognitionBase
from src.agents_modules.cognition.planning import SubtaskSchema, PlanSchema
from src.agents_modules.cognition.context_schema import ContextSchema
from src.agents_modules.memory.memory_base import MemoryModule
from src.agents_modules.memory.memory_item import MemoryItem, MsgRole
from src.agents_modules.action_system.action_system_base import ActionSystem
from src.agents_modules.world_model.world_model_base import WorldModelBase
from src.prompts.prompt_registry import (
    ENRICH_MEMORY_PROMPT,
)
from utils.deepseek_llm import DeepSeekLLM
from utils.scenario_registry import ScenarioRegistry

# ===================================================================
#                   Environment & default constants
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
MemoryContext   = Annotated[Dict[str, Any], "memory_context"]
IntermediateSteps = Annotated[List[Dict[str, Any]], "intermediate_steps"]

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
    ) -> None:
        self.input_queue: "asyncio.Queue[dict[str, Any]]" = asyncio.Queue()
        # LLMs
        self.llm = ChatOpenAI(model="gpt-4o", temperature=llm_temperature)
        self.aux_llm = ChatOpenAI(model="gpt-4o-mini", temperature=llm_temperature)
        #self.aux_llm = DeepSeekLLM()

        # Core modules
        self.profile = profile
        self.perception = PerceptionModule(
            name=f"{profile.basic.name}_perception",
            launch_gui=launch_gui,
            input_queue=self.input_queue,
            main_loop=asyncio.get_running_loop(),
        )
        self.memory = MemoryModule(profile=profile, llm=self.llm, use_vectors=True)
        self.cognition = CognitionBase(llm=self.llm, profile=profile)
        self.world_model = WorldModelBase(profile, self.llm, environment_layout)

        # Action system
        self.action_sys = ActionSystem()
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
        graph = StateGraph(dict)

        # --------------------------- INITIALIZE ---------------------------
        async def initialize(state: Dict[str, Any]):
            self.perception.log_to_gui("[Initialize] start", channel="process")
            # ~~~~~~ Initialize Profile ~~~~~~
            state["profile_prompt"] = self.profile.build_system_prompt()

            # ~~~~~~ Initialize World Model ~~~~~~
            ws = await self.world_model.export_current_state()
            updates = {
                "profile_prompt": self.profile.build_system_prompt(),
                "world_state": ws,
                "loop_count": 0,
            }

            state.update(updates)

            self.perception.log_to_gui(f"[Initialize] Agent Profile:{updates['profile_prompt']}", channel="process")
            self.perception.log_to_gui(f"[Initialize] Current World State: {ws}", channel="process")
            self.perception.log_to_gui("[Initialize] end", channel="process")
            return state

        # --------------------------- ROUTER -------------------------------
        def route_msg_role(state: Dict[str, Any]):
            self.perception.log_to_gui("[Router] dispatching", channel="process")
            mi = state.get("perception_item")
            if mi is None:
                role = MsgRole.TASK.value
            else:
                role = mi.msg_role.value
            state["_route_key"] = role
            self.perception.log_to_gui(f"[Router] Message role: {role}", channel="process")
            return state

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
                p = await self.world_model.predict_future(
                    w_state,
                    act,
                    mode="greedy",
                    full_mode=False
                )
                if p:
                    preds[act] = p

            state.update(
                {
                    "input": mi.content,
                    "world_state": w_state,
                    "perceive_predicted_states": preds,
                }
            )
            self.perception.log_to_gui("[SkipPerceive] end", channel="process")
            return state

        # --------------------------- UPDATE PROFILE ------------------------
        async def update_profile(state: Dict[str, Any]):
            self.perception.log_to_gui("[ProfileΔ] start", channel="process")
            mi: MemoryItem = state["memory_item"]
            delta = mi.meta.get("profile_delta", {}) if mi.meta else {}
            if delta:
                logger.info("[ProfileΔ] Applying: %s", delta)
                self.profile.merge(Profile(**delta))
            state.update({"status": "done"})
            self.perception.log_to_gui("[ProfileΔ] end", channel="process")
            return state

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
                p = await self.world_model.predict_future(w_state, act)
                if p:
                    preds[act] = p

            state.update(
                {
                    "perception_item": mi,
                    "world_state": w_state,
                    "perceive_predicted_states": preds,
                }
            )
            self.perception.log_to_gui("[Perceive] end", channel="process")
            return state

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

            fewshots = self.cognition.immediate_mgr.select_fewshots(
                goal,
                top_k=1
            )
            mem_ctx: MemoryContext = state.get("memory_context", {})
            mem_ctx["fewshots"] = fewshots

            self.perception.log_to_gui(f"[Planning] start for task {task_id}", channel="process")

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

            fewshots = self.cognition.immediate_mgr.select_fewshots(
                subtask.get("description", str(subtask)),
                top_k=1
            )
            for fewshot in fewshots:
                self.memory.add_scratch(
                    task_id,
                    f"Fewshots: {fewshot}"
                )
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
            detailed_subtasks = []
            if plan_schema_dict and "subtasks" in plan_schema_dict:
                state["detailed_subtasks"] = plan_schema_dict["subtasks"]
            else:
                state["detailed_subtasks"] = [{"step": subtask["step"], "params": subtask.get("params", {})}]

            existing_intermediate_steps = state.get("intermediate_steps", [])
            existing_intermediate_steps.append({
                "thought": res["thought"],
                "decision": res["decision"],
                "strategy": res["strategy"],
                "subtask": subtask,
            })

            updates = {
                "current_subtask": subtask,
                "strategy": res["strategy"],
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
            if not state["detailed_subtasks"]:
                state["status"] = "done_detailed"
            else:
                detailed_subtask = state["detailed_subtasks"].pop(0)
                state["current_detailed_subtask"] = detailed_subtask
                state["decision_step"] = detailed_subtask["step"]
                state["decision_params"] = detailed_subtask.get("params", {})
                state["status"] = "continue_detailed"
            return state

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

            primary = self.action_sys.execute_action(step, params)
            state["action_result"] = {"primary": primary}
            success = primary.get("success", False)

            self.perception.log_to_gui(
                f"[ExecuteAction] {step} end → success={success}",
                channel="process"
            )
            return state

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

            ctx = state.get("memory_context", {}).copy()
            scenario_value = state.get("scenario", "default")

            if isinstance(scenario_value, dict):
                scenario_value = scenario_value.get("answer", "default")

            ctx["scenario"] = scenario_value
            schema = ContextSchema(**ctx, task_id=fb_item.task_id)
            self.cognition.learn_task_feedback(
                feedback=feedback_dict,
                context=schema,
                agent_id=self.profile.basic.name,
                strategy=state.get("strategy"),
                planner_name=getattr(self.cognition, "_last_planner", None),
            )
            self.perception.log_to_gui("[Feedback] end", channel="process")
            return state

        # --------------------------- SHORT-TERM LEARN -----------------------
        async def short_term_learn(state: Dict[str, Any]):
            self.perception.log_to_gui("[ShortTermLearn] start", channel="process")
            mi = state["perception_item"]
            action_full = dict(
                state["current_subtask"], result=state["action_result"]["primary"]
            )
            ctx = state.get("memory_context", {}).copy()

            # Fix a scenario
            scenario = ctx.get("scenario", "default")
            if isinstance(scenario, dict):
                scenario = scenario.get("answer", "default")
            elif isinstance(scenario, str):
                scenario = [scenario]
            ctx["scenario"] = scenario if isinstance(scenario, list) else [str(scenario)]

            # Fix procedure
            procedure_list = ctx.get("procedure", [])
            fixed_procedure = []
            for item in procedure_list:
                if isinstance(item, dict) and "text" in item:
                    fixed_procedure.append(item["text"])
                else:
                    fixed_procedure.append(str(item))
            ctx["procedure"] = fixed_procedure

            # Fix wm_history
            wm_history = ctx.get("wm_history")
            if isinstance(wm_history, str):
                ctx["wm_history"] = [wm_history]
            elif wm_history is None:
                ctx["wm_history"] = []

            # ✅ Fix reasoning_chain
            reasoning_chain = [
                s["thought"].final_answer if hasattr(s["thought"], "final_answer") else str(s["thought"])
                for s in state.get("intermediate_steps", [])
            ]

            ctx_schema = ContextSchema(
                memory_context=ctx,
                predicted_states=state.get("predicted_states", {}),
                task_id=mi.task_id,
                current_subtask=state["current_subtask"],
                reasoning_chain=reasoning_chain,
            )

            low_learning_output, low_correction_payload = self.cognition.learn_short_term(
                thought=state["current_thought"],
                action=action_full,
                result=state["action_result"]["primary"],
                level= "low",
                context=ctx_schema,
                strategy=state["strategy"],
                task_id=mi.task_id,
                agent_id=self.profile.basic.name,
                used_reasoner_name=state["strategy"],
            )
            self.perception.log_to_gui(
                f"[ShortTermLearn] Learning output:{low_learning_output}, "
                f"Correction payload:{low_correction_payload}",
                channel="process"
            )

            mid_learning_output, mid_correction_payload = self.cognition.learn_short_term(
                thought=state["current_thought"],
                action=action_full,
                result=state["action_result"]["primary"],
                level= "mid",
                context=ctx_schema,
                strategy=state["strategy"],
                task_id=mi.task_id,
                agent_id=self.profile.basic.name,
                used_reasoner_name=state["decision"],
            )
            self.perception.log_to_gui(
                f"[ShortTermLearn] Learning output:{mid_learning_output}, "
                f"Correction payload:{mid_correction_payload}",
                channel="process"
            )

            high_learning_output, high_correction_payload = self.cognition.learn_short_term(
                thought=state["current_thought"],
                action=action_full,
                result=state["action_result"]["primary"],
                level= "high",
                context=ctx_schema,
                strategy=state["strategy"],
                task_id=mi.task_id,
                agent_id=self.profile.basic.name,
                used_reasoner_name=state["decision"],
            )
            self.perception.log_to_gui(
                f"[ShortTermLearn] Learning output:{high_learning_output}, "
                f"Correction payload:{high_correction_payload}",
                channel="process"
            )
            low_reflection = low_learning_output.get("reflection_layer", "")
            mid_reflection = mid_learning_output.get("reflection_layer", "")
            high_reflection = high_learning_output.get("reflection_layer", "")

            full_reflection = "\n\n".join([
                f"[Low-level Reflection]\n{low_reflection}" if low_reflection else "",
                f"[Mid-level Reflection]\n{mid_reflection}" if mid_reflection else "",
                f"[High-level Reflection]\n{high_reflection}" if high_reflection else ""
            ]).strip()

            state["last_reflection"] = full_reflection

            self.perception.log_to_gui("[ShortTermLearn] end", channel="process")
            return state

        # ------------------------ META-STRATEGY TUNING -----------------------
        async def meta_tuning(state: Dict[str, Any]):
            self.perception.log_to_gui("[MetaTuning] start", channel="process")
            success = state["action_result"]["primary"].get("success", False)
            reward = 1.0 if success else 0.2

            try:
                self.cognition.update_meta_strategy(
                    planner_name=getattr(
                        self.cognition, "_last_planner", "default_planner"
                    ),
                    planner_reward=reward,
                    reasoner_name=getattr(
                        self.cognition, "_last_strategy", "default_reasoner"
                    ),
                    reasoner_reward=reward,
                    reflection_meta={"steps": state.get("intermediate_steps", [])},
                )
                logger.info(
                    "[MetaTuning] Planner/Reasoner weights updated (r=%.1f)", reward
                )
            except Exception as e:
                logger.error("[MetaTuning] update_meta_strategy failed: %s", e)

            self.perception.log_to_gui("[MetaTuning] end", channel="process")
            return state

        # ----------------------- REFLECTION EVOLVE --------------------------
        async def reflection_evolve(state: Dict[str, Any]):
            """Drain reflection pool → long-term learning → procedural memory store."""
            self.perception.log_to_gui("[ReflectionEvolve] start", channel="process")
            reflections = self.memory.drain_reflections()
            if not reflections:
                return state

            mi = state["perception_item"]
            episodes = [r for r in reflections]
            ltm_out = self.cognition.learn_long_term(
                episodes=episodes,
                task_id=mi.task_id,
                agent_id=self.profile.basic.name,
            )

            proc_steps = ltm_out.get("procedural_steps", [])
            if proc_steps:
                proc_meta = {
                    "name": f"proc_{mi.task_id}",
                    "description": "Procedure auto-derived from long-term reflections",
                    "task_id": mi.task_id,
                    "source": "long_term_learning",
                }
                try:
                    self.memory.add_to_procedural(proc_meta, proc_steps)
                    logger.info("[Reflection] ✅ %d procedural steps stored", len(proc_steps))
                except Exception as e:
                    logger.error("[Reflection] storing procedure failed: %s", e)

            logger.info("[Reflection] %d reflections migrated to LTM", len(reflections))
            self.perception.log_to_gui("[ReflectionEvolve] end", channel="process")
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
        graph.add_node("reflection_evolve", reflection_evolve)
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
        graph.add_edge("meta_tuning", "reflection_evolve")
        graph.add_edge("reflection_evolve", "decision")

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