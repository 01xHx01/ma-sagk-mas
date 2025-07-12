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
from typing import Dict, Any, List
from pydantic import BaseModel, Field, ValidationError

# ========== Third-Party Packages ==========
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

# ========== Internal Application Modules ==========
from src.agents_modules.profiling import Profile
from src.agents_modules.perception.perception import PerceptionModule
from src.agents_modules.cognition.cognition_base import CognitionBase
from src.agents_modules.cognition.context_schema import ContextSchema
from src.agents_modules.memory.memory_base import MemoryModule
from src.agents_modules.memory.memory_item import MemoryItem, MsgRole
from src.agents_modules.action_system.action_system_base import ActionSystem
from src.agents_modules.world_model.world_model_base import WorldModelBase
from utils.deepseek_llm import DeepSeekLLM
from utils.scenario_registry import ScenarioRegistry
from config import LOG_DIR

# ===================================================================
#                   Environment & default constants
# ===================================================================
logger = logging.getLogger(__name__)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
def task_feedback(
    feedback: Dict[str, Any],
    *,
    task_id: str,
    agent_id: str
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
    Enrich a perception_item by predicting meta fields using LLM first, with a fallback heuristic.
    """
    mi = state.get("perception_item")
    if not mi:
        print("[Enrich Node] No perception_item found, skipping enrichment.")
        return state

    meta = mi.meta

    # Query STM for similar items (for redundancy stats)
    num_similars = 0
    avg_score = 0.0

    if stm and stm.use_vectors and stm.index:
        try:
            similar_items = stm.query(mi.content, k=5)
            scores = [item["score"] for item in similar_items]
            num_similars = len(similar_items)
            avg_score = sum(scores) / max(num_similars, 1)
            # Clamp score to [0, 1]
            avg_score = max(0.0, min(avg_score, 1.0))
            print(f"[Enrich Node] STM similar items: {num_similars}, avg score: {avg_score:.3f}")
        except Exception as e:
            print(f"[Enrich Node] STM query error: {e}")

    # Build context block
    context_block = {
        "task_context": task_context or "",
        "agent_profile": agent_profile.to_dict() if agent_profile else {},
        "world_state": world_state or {},
    }

    llm_success = False

    if llm:
        try:
            # Refined English prompt
            prompt = (
                f"You are a memory scoring module. Based on the following details, "
                f"generate meta field scores as a JSON object.\n\n"
                f"## Memory Content\n{mi.content}\n\n"
                f"## Similar Memory Stats\n"
                f"Number of similar items: {num_similars}\n"
                f"Average similarity score: {avg_score:.3f}\n\n"
                f"## Task Context\n{context_block['task_context']}\n\n"
                f"## Agent Profile\n{context_block['agent_profile']}\n\n"
                f"## Current World State\n{context_block['world_state']}\n\n"
                f"Return JSON with the following fields:\n"
                f'{{"redundancy": float, "scarcity": float, "transfer": float, '
                f'"importance": float, "relevance": float, "entities": [...], "intent": str}}'
            )

            raw_output = llm.invoke(prompt)

            # Try to parse JSON
            json_str = raw_output.strip().split("```")[-1] if "```" in raw_output else raw_output
            parsed = MetaScoreSchema.model_validate_json(json_str)
            meta.update(parsed.model_dump())
            llm_success = True
            print("[Enrich Node] ✅ Meta fields set from LLM.")
        except (ValidationError, Exception) as e:
            print(f"[Enrich Node] ⚠️ LLM enrichment failed: {e}")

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
        print("[Enrich Node] ✅ Meta fields set from fallback heuristic.")

    # Update scores
    mi.update_item_scores()
    state["perception_item"] = mi

    print(f"[Enrich Node] Final meta: {meta}")
    print(f"[Enrich Node] Updated scores: "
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
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=llm_temperature)
        self.aux_llm = DeepSeekLLM()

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

        # Scenario canonicaliser
        self.registry = ScenarioRegistry(llm=self.aux_llm)

        # Memory hyperparameter tuning
        f = profile.get_memory_filter_params()
        self.memory.tune_hyper_params(
            lambda_vals=[f["quality_threshold"]], forget_thr=f["privacy_threshold"]
        )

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
            # ~~~~~~ Initialize World Model ~~~~~~
            # TODO: World model event bus subscribe Memory Module
            state.setdefault(
                "world_state", await self.world_model.initialize()
            )
            state["loop_count"] = 0
            self.perception.log_to_gui("[Initialize] end", channel="process")
            return state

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

        # --------------------------- ROUTER -------------------------------
        def route_msg_role(state: Dict[str, Any]):
            self.perception.log_to_gui("[Router] dispatching", channel="process")
            mi = state.get("memory_item")
            if mi is None:
                role = MsgRole.TASK.value
            else:
                role = mi.msg_role.value
            state["_route_key"] = role
            return state

        # --------------------------- SKIP-PERCEIVE ------------------------
        async def skip_perceive(state: Dict[str, Any]):
            self.perception.log_to_gui("[SkipPerceive] start", channel="process")
            mi: MemoryItem = state["memory_item"]
            logger.info("[SkipPerceive] msg_role=%s", mi.msg_role)

            # Ensure working-memory session
            self.memory.start_task(mi.task_id or "task_unknown")

            # Update memories
            self.memory.add_perception(mi.task_id or "task_unknown", mi)
            self.memory.add_to_stm(mi)

            # World-model update & prediction
            w_state = await self.world_model.update_state(mi)
            preds: Dict[str, Any] = {}
            for act in self.action_sys.action_registry:
                p = await self.world_model.predict_future(w_state, act)
                if p:
                    preds[act] = p

            state.update(
                {
                    "perception_item": mi,
                    "input": mi.content,
                    "world_state": w_state,
                    "predicted_states": preds,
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
            self.memory.add_to_stm(mi)
            w_state = await self.world_model.update_state(mi)

            preds: Dict[str, Any] = {}
            for act in self.action_sys.action_registry:
                p = await self.world_model.predict_future(w_state, act)
                if p:
                    preds[act] = p

            state.update(
                {
                    "perception_item": mi,
                    "input": mi.content,
                    "world_state": w_state,
                    "predicted_states": preds,
                }
            )
            self.perception.log_to_gui("[Perceive] end", channel="process")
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
                task_context="task summary",
            )

        # --------------------------- QUERY MEMORY --------------------------
        async def query_memory(state: Dict[str, Any]):
            self.perception.log_to_gui("[QueryMemory] start", channel="process")
            q = state["input"]
            wm_history = self.memory.get_working_memory_history(
                state["perception_item"].task_id, last_n=6
            )
            state["memory_context"] = {
                "semantic": self.memory.query_semantic(q),
                "scenario": self.memory.query_scenario_learning(q),
                "procedure": self.memory.query_procedure(q),
                "wm_history": wm_history,
                "recommendations": self.memory.recommend_next_procedures("default"),
            }
            self.perception.log_to_gui("[QueryMemory] end", channel="process")
            return state

        # --------------------------- PLANNING ------------------------------
        async def planning(state: Dict[str, Any]):
            self.perception.log_to_gui("[Planning] start", channel="process")
            ctx = dict(
                state["memory_context"],
                predicted_states=state.get("predicted_states", {}),
                scenario=state.get("scenario", "default")
            )
            subtasks = self.cognition.plan(
                goal=state["perception_item"].content,
                context=ctx,
                action_registry=self.action_sys.action_registry,
            )
            state.update(
                {
                    "planned_subtasks": subtasks,
                    "status": "continue" if subtasks else "done",
                }
            )
            self.perception.log_to_gui("[Planning] end", channel="process")
            return state

        # --------------------------- REASONING -----------------------------
        async def reasoning(state: Dict[str, Any]):
            self.perception.log_to_gui("[Reasoning] start", channel="process")
            if not state.get("planned_subtasks"):
                state["status"] = "done"
                return state

            subtask = state["planned_subtasks"].pop(0)
            fewshot = self.memory.extract_recent_steps_for_fewshot(
                state["perception_item"].task_id, num_steps=3
            )

            full_ctx = {
                "scenario": state.get("scenario", "default"),
                **state.get("memory_context", {}),
                "current_subtask": subtask,
                "few_shots": fewshot,
            }
            res = self.cognition.reason(state["perception_item"].content, full_ctx)

            # write WM dialogue & scratch
            self.memory.add_dialogue(
                state["perception_item"].task_id,
                role="assistant",
                content=f"Thought: {res['thought']} — Decision: {res['decision']}",
            )
            self.memory.add_scratch(
                state["perception_item"].task_id,
                f"{res['thought']}\n{res['strategy']}",
            )

            state.setdefault("intermediate_steps", []).append(
                {
                    "thought": res["thought"],
                    "decision": res["decision"],
                    "strategy": res["strategy"],
                    "subtask": subtask,
                }
            )
            state.update(
                {
                    "current_subtask": subtask,
                    "current_thought": res["thought"],
                    "decision": res["decision"],
                    "strategy": res["strategy"],
                }
            )
            self.perception.log_to_gui("[Reasoning] end", channel="process")
            return state

        # --------------------------- EXECUTE ACTION ------------------------
        async def execute_action(state: Dict[str, Any]):
            self.perception.log_to_gui("[ExecuteAction] start", channel="process")
            st = state.get("current_subtask")
            if not st:
                state["action_result"] = {"primary": {"success": True}}
                return state
            primary = self.action_sys.execute_action(st["step"], st.get("params", {}))
            state["action_result"] = {"primary": primary}
            success = state["action_result"]["primary"].get("success", False)
            self.perception.log_to_gui(f"[ExecuteAction] end → success={success}", channel="process")
            return state

        # --------------------------- FEEDBACK ---------------------------- #
        async def feedback(state: Dict[str, Any]):
            self.perception.log_to_gui("[Feedback] start", channel="process")
            primary = state["action_result"]["primary"]
            feedback_dict = {
                "success": primary.get("success"),
                "completion_time": primary.get("time_cost"),
                "resource_cost": primary.get("resource_cost"),
                "errors": primary.get("error"),
                "productivity_score": primary.get("score"),
            }

            fb_item = task_feedback(
                feedback=feedback_dict,
                task_id=state["perception_item"].task_id,
                agent_id=self.profile.basic.name,
            )
            fb_item.msg_role = MsgRole.FEEDBACK

            self.memory.add_perception(fb_item.task_id, fb_item)
            self.memory.add_to_stm(fb_item)

            ctx = state.get("memory_context", {}).copy()
            scenario_value = ctx.get("scenario", "default")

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
                s.content if hasattr(s, "content") else str(s)
                for s in state.get("intermediate_steps", [])
            ]

            ctx_schema = ContextSchema(
                memory_context=ctx,
                predicted_states=state.get("predicted_states", {}),
                task_id=mi.task_id,
                current_subtask=state["current_subtask"],
                reasoning_chain=reasoning_chain,
            )

            self.cognition.learn_short_term(
                thought=state["current_thought"],
                action=action_full,
                result=state["action_result"]["primary"],
                goal=mi.content,
                context=ctx_schema,
                strategy=state["strategy"],
                task_id=mi.task_id,
                agent_id=self.profile.basic.name,
                used_reasoner_name=state["decision"],
            )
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
            state["loop_count"] += 1
            done_due_to_loops = state["loop_count"] > self.max_loops
            done_due_to_planner = not state.get("planned_subtasks")
            explicit_done = state.get("status") == "done"
            done = done_due_to_loops or done_due_to_planner or explicit_done

            if done:
                try:
                    self.memory.complete_task(state["perception_item"].task_id)
                    await self.world_model.save_checkpoint()
                    logger.info("[Decision] Task finished. Checkpoint saved.")
                except Exception as e:
                    logger.error("[Decision] checkpoint error: %s", e)
                state["status"] = "done"
            else:
                state["status"] = "continue"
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

        # Linear chains from both perception paths
        linear = [
            "infer_scenario",
            "enrich_meta",
            "query_memory",
            "planning",
            "reasoning",
            "execute_action",
            "feedback",
            "short_term_learn",
            "meta_tuning",
            "reflection_evolve",
            "decision",
        ]
        for a, b in zip(["perceive"] + linear[:-1], linear):
            graph.add_edge(a, b)
        for a, b in zip(["skip_perceive"] + linear[:-1], linear):
            graph.add_edge(a, b)
        graph.add_edge("update_profile", "decision")

        # Loop condition
        graph.add_conditional_edges(
            "decision", lambda s: s["status"], {"continue": "reasoning", "done": END}
        )

        return graph.compile()