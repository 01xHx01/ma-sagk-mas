
# action_system_base.py

from .nodes.planner_node import planner_node
from .nodes.action_node import action_node
from .nodes.reflexion_node import reflexion_node
from .nodes.tool_use_node import tool_use_node

class ActionSystem:
    def __init__(
            self,
            memory,
            world_model,
            transition_model,
            correction_model,
            cognition_module,
            planner,
            reasoner,
            perception):
        self.memory = memory
        self.world_model = world_model
        self.transition_model = transition_model
        self.correction_model = correction_model
        self.cognition_module = cognition_module
        self.planner = planner
        self.reasoner = reasoner
        self.perception = perception

    def run_task(
            self,
            task_id: str,
            goal: str,
            toolkit=None):
        print(f"=== Starting task: {task_id} ===")
        self.memory.start_task(task_id)
        self.world_model.reset_state()

        # Perceive initial state
        perception_data = self.perception.capture_initial()
        print(f"[Perception] Data: {perception_data}")
        
        features = self.world_model.extract_state_features(perception_data)
        self.world_model.update_state(features)

        # PlannerNode
        plan = planner_node(self.planner, self.cognition_module, self.memory, goal)
        print(f"[PlannerNode] Plan: {plan}")

        state = {
            "goal": goal,
            "plan": plan,
            "step": 0,
            "reflexion_triggered": False
        }

        # Main loop
        print("=== Action Loop start ===")
        while state["step"] < len(plan):
            current_action = state["plan"][state["step"]]
            print(f"[Loop] Step {state['step']} - Action: {current_action}")

            # ActionNode
            result = action_node(
                current_action,
                self.cognition_module,
                self.memory,
                self.world_model,
                self.transition_model,
                self.correction_model
            )
            print(f"[ActionNode] Result: {result}")

            # ToolUseNode - 示例模拟请求
            tool_requests = [
                {"tool": "search_tool", "params": {"query": f"Info about {current_action}"}},
                {"tool": "weather_tool", "params": {"location": "Shanghai"}}
            ]

            if toolkit:
                tool_results = tool_use_node(
                    toolkit,
                    self.memory,
                    self.world_model,
                    state["step"],
                    tool_requests
                )
                print(f"[ToolUseNode] Results: {tool_results}")

            # ReflexionNode
            reflexion_triggered = reflexion_node(self.memory, self.cognition_module, state["step"])
            print(f"[ReflexionNode] reflexion_triggered: {reflexion_triggered}")

            state["reflexion_triggered"] = reflexion_triggered

            state["step"] += 1

        self.memory.complete_task(task_id, summarize=True)
        self.memory.clear()
        print(f"=== Task {task_id} completed ===")
