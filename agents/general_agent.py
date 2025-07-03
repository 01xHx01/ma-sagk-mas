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
from typing import Dict, Any, List

# ========== Third-Party Packages ==========
from langgraph.graph import StateGraph, END

# ===================================================================
#                             CLASS: GeneralAgent
# ===================================================================
class AgentBase:
    def __init__(
            self,
            profile,
            perception,
            memory,
            cognition,
            world_model,
            action_sys
    ):
        """
        Initializes the AgentBase class with given components and tunes the memory hyperparameters.

        Args:
            profile: The agent's profile component.
            perception: The perception module.
            memory: The memory system.
            cognition: The cognition and reasoning module.
            world_model: The world model component.
            action_sys: The action execution system.
        """
        self.profile = profile
        self.perception = perception
        self.memory = memory
        self.cognition = cognition
        self.world_model = world_model
        self.action_sys = action_sys
        self.task_id = "default_task" # TODO： task_id应该从perception中获取，查看perceptionGUI

        filter_params = self.profile.get_memory_filter_params()
        self.memory.tune_hyper_params(
            lambda_vals=[filter_params["quality_threshold"]],
            forget_thr=filter_params["privacy_threshold"]
        )

    def build_graph(self):
        """
        Builds and compiles the agent's StateGraph, defining nodes for each cognitive and behavioral stage.

        Returns:
            A compiled StateGraph representing the agent's workflow.
        """
        graph = StateGraph(dict)

        def initialize_profile_node(state: Dict[str, Any]):
            """
            Initializes the profiling prompt and starts the working memory task.

            Args:
                state: The current agent state.

            Returns:
                Updated state after initialization.
            """
            print("[Init] Profiling prompt:")
            print(self.profile.build_system_prompt())

            self.memory.start_task(self.task_id)
            state["loop_count"] = 0
            return state

        def perceive_input_node(state: Dict[str, Any]):
            """
            Perceives input using the perception module and stores the resulting item in STM and working memory.

            Args:
                state: The current agent state.

            Returns:
                Updated state containing the perception item.
            """
            input_text = state.get("input", "")
            perception_result = self.perception(input_text, agent=self)
            perception_item = perception_result.get("events", [None])[0]

            state["perception_item"] = perception_item
            self.memory.add_to_stm(perception_item)
            self.memory.add_perception(self.task_id, perception_item)
            return state

        def query_memory_node(state: Dict[str, Any]):
            """
            Queries multi-layered memories and reflection pools for cognition.

            Args:
                state: The current agent state.

            Returns:
                Updated state containing memory context information.
            """
            query_text = state.get("input", "")
            semantic = self.memory.query_semantic(query_text)
            scenario = self.memory.query_scenario(query_text)
            procedure = self.memory.query_procedure(query_text)
            reflections = self.cognition.get_reflection(query_text)
            few_shots = self.cognition.get_few_shot_examples()

            state["memory_context"] = {
                "semantic": semantic,
                "scenario": scenario,
                "procedure": procedure,
                "reflections": reflections,
                "few_shots": few_shots
            }
            return state

        def planning_node(state: Dict[str, Any]):
            """
            Plans subtasks based on the perception observation and memory context.

            Args:
                state: The current agent state.

            Returns:
                Updated state with planned subtasks.
            """
            observation = state["perception_item"].content if state["perception_item"] else "No perception"
            ctx = state["memory_context"]

            plan_result = self.cognition.plan(
                goal=observation,
                context=ctx,
                action_registry=self.action_sys.action_registry
            )
            valid_subtasks = [
                s for s in (plan_result or [])
                if s.get("step") in self.action_sys.action_registry
            ]

            state["planned_subtasks"] = valid_subtasks

            if not valid_subtasks:
                print("[Planner] No valid subtasks → task finished.")
                state["status"] = "done"
            else:
                state["status"] = "continue"
            return state

        def reasoning_node(state: Dict[str, Any]):
            """
            Executes reasoning on the current subtask and updates reflections and working memory.

            Args:
                state: The current agent state.

            Returns:
                Updated state with cognition outputs.
            """
            subtasks = list(state.get("planned_subtasks") or [])
            if not subtasks:
                state["cognition_output"] = {
                    "thought": "All subtasks completed.",
                    "decision": "noop",
                    "subtask": None,
                }
                return state
            else:
                current_subtask = subtasks.pop(0)
                state["planned_subtasks"] = subtasks

            observation = state["perception_item"].content if state["perception_item"] else "No perception"
            ctx = state["memory_context"]
            ctx["current_subtask"] = current_subtask

            reasoning_result = self.cognition.reason(observation, ctx)
            if hasattr(reasoning_result, "thought"):
                thought = reasoning_result.thought
            else:
                thought = reasoning_result

            if isinstance(thought, dict):
                thought = thought.get("input", str(thought))

            if not isinstance(thought, str):
                thought = str(thought)
            decision = reasoning_result.get("decision")
            strategy = reasoning_result.get("strategy")

            self.cognition.add_reflection(
                level="short_term",
                content=thought,
                meta={"decision": decision, "strategy": strategy}
            )

            self.memory.add_dialogue(
                self.task_id,
                role="agent",
                content=thought
            )

            self.memory.add_scratch(
                self.task_id,
                content=f"Current subtask: {current_subtask}"
            )

            state["cognition_output"] = {
                "thought": thought,
                "strategy": strategy,
                "decision": decision,
                "subtask": current_subtask
            }
            return state

        def action_execute_node(state: Dict[str, Any]):
            """
            Executes the current subtask by invoking the action system.

            Args:
                state: The current agent state.

            Returns:
                Updated state with action results.
            """
            subtask = state["cognition_output"]["subtask"]
            if not subtask:
                state["action_result"] = [{"success": True, "output": "noop"}]
                return state
            action_name = subtask.get("step")
            params = subtask.get("params", {})

            res = self.action_sys.execute_action(action_name, params)
            state["action_result"] = [res]
            return state

        def feedback_learn_node(state: Dict[str, Any]):
            """
            Performs learning based on action results and drains reflection pool.

            Args:
                state: The current agent state.

            Returns:
                Updated state after learning updates.
            """
            thought = state["cognition_output"]["thought"]
            strategy = state["cognition_output"]["strategy"]
            decision = state["cognition_output"]["decision"]
            print("decision", decision)
            results = state["action_result"]

            self.cognition.learn_immediate(
                obs=state["perception_item"].content,
                task_id=self.task_id,
                agent_id=self.profile.basic.name
            )

            for res in results:
                feedback = {
                    "success": res.get("success", False),
                    "output": res.get("output", ""),
                    "error": res.get("error", "")
                }

                self.cognition.learn_short_term(
                    thought=thought,
                    action=res,
                    result=feedback,
                    goal=state["perception_item"].content,
                    task_type="default",
                    strategy=strategy,
                    task_id=self.task_id,
                    agent_id=self.profile.basic.name,
                    used_reasoner_name=decision
                )

                self.cognition.learn_task_feedback(
                    feedback=feedback,
                    task_id=self.task_id,
                    agent_id=self.profile.basic.name
                )

            self.memory.drain_reflections()
            return state

        def update_world_model_node(state: Dict[str, Any]):
            """
            Updates the world model state and corrects the model based on perception and actions.

            Args:
                state: The current agent state.

            Returns:
                Updated state after world model update.
            """
            perception_item = state.get("perception_item")
            results = state.get("action_result")

            if perception_item:
                self.world_model.update_state(perception_item)

            for res in results:
                if res.get("success"):
                    self.world_model.correct_model({
                        "failed_action": "",
                        "memory_item": perception_item,
                        "cognition_reflection": state["cognition_output"]
                    })

            return state

        def meta_strategy_tuning_node(state: Dict[str, Any]):
            """
            Dynamically adjusts meta-strategy weights and memory hyperparameters.

            Args:
                state: The current agent state.

            Returns:
                Updated state after meta-strategy adjustments.
            """
            self.cognition.update_planner_reward("least_to_most", 1.0)
            self.cognition.decay_reasoner_weights()
            self.memory.tune_hyper_params()
            return state

        def decision_check_node(state: Dict[str, Any]):
            """
            Checks whether the task is complete. If complete, finalizes memory and performs long-term learning.

            Args:
                state: The current agent state.

            Returns:
                Updated state with task status.
            """
            state["loop_count"] = state.get("loop_count", 0) + 1

            if state.get("status") != "done":
                state["status"] = "continue" if state.get("planned_subtasks") else "done"

            if state["loop_count"] > 20:
                print("[DecisionCheck] Loop-count > 20 → force stop.")
                state["status"] = "done"

            if state["status"] == "done":
                episodic_traces, formatted_summary = self.memory.complete_task(self.task_id)
                self.cognition.learn_long_term(
                    episodes=[formatted_summary],
                    task_id=self.task_id,
                    agent_id=self.profile.basic.name,
                )
                self.world_model.save_checkpoint()
            return state

        # Node registration
        graph.add_node("initialize_profile", initialize_profile_node)
        graph.add_node("perceive_input", perceive_input_node)
        graph.add_node("query_memory", query_memory_node)
        graph.add_node("planning_node", planning_node)
        graph.add_node("reasoning_node", reasoning_node)
        graph.add_node("action_execute", action_execute_node)
        graph.add_node("feedback_learn", feedback_learn_node)
        graph.add_node("update_world_model", update_world_model_node)
        graph.add_node("meta_strategy_tuning", meta_strategy_tuning_node)
        graph.add_node("decision_check", decision_check_node)

        graph.set_entry_point("initialize_profile")
        graph.add_edge("initialize_profile", "perceive_input")
        graph.add_edge("perceive_input", "query_memory")
        graph.add_edge("query_memory", "planning_node")
        graph.add_edge("planning_node", "reasoning_node")
        graph.add_edge("reasoning_node", "action_execute")
        graph.add_edge("action_execute", "feedback_learn")
        graph.add_edge("feedback_learn", "update_world_model")
        graph.add_edge("update_world_model", "meta_strategy_tuning")
        graph.add_edge("meta_strategy_tuning", "decision_check")
        graph.add_conditional_edges(
            "decision_check",
            lambda state: state["status"],
            {
                "continue": "reasoning_node",
                "done": END
            }
        )
        graph.set_finish_point("decision_check")

        return graph.compile()


