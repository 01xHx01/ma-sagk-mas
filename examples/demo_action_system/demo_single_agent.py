
# demo_single_agent.py

import sys
sys.path.append("/mnt/data")

from agents_modules.action_system.action_system_base import ActionSystem
from .perception_module import DummyPerception

# Dummy modules
class DummyMemory:
    def start_task(self, task_id):
        print(f"[Memory] start_task: {task_id}")
    def complete_task(self, task_id, summarize=True):
        print(f"[Memory] complete_task: {task_id}, summarize={summarize}")
    def clear(self):
        print("[Memory] clear")
    def append_scratchpad(self, content):
        print(f"[Memory] append_scratchpad: {content}")
    def write_event(self, event):
        print(f"[Memory] write_event: {event}")
    def drain_reflections(self, max_items=3):
        return [f"Reflection {i}" for i in range(max_items)]

class DummyWorldModel:
    def reset_state(self):
        print("[WorldModel] reset_state")
    def extract_state_features(self, perception_data):
        print(f"[WorldModel] extract_state_features from {perception_data}")
        return {"features": "dummy"}
    def update_state(self, features):
        print(f"[WorldModel] update_state: {features}")
    def get_state(self):
        return {"state": "dummy_state"}

class DummyPlanner:
    def plan(self, cognition_module, goal):
        print(f"[Planner] plan for goal: {goal}")
        return ["action_1", "action_2", "action_3"]

class DummyCognitionModule:
    def perceive(self, raw_input):
        print(f"[Cognition] perceive: {raw_input}")
        return "dummy_result"

class DummyTransitionModel:
    def predict(self, state, action):
        print(f"[TransitionModel] predict state: {state}, action: {action}")
        return {"predicted_state": "next_state"}
    def record_transition(self, state, action, next_state):
        print(f"[TransitionModel] record_transition: {state} --{action}--> {next_state}")

class DummyCorrectionModel:
    def apply_feedback(self, failed_action, feedback_data):
        print(f"[CorrectionModel] apply_feedback: {failed_action}, feedback: {feedback_data}")

# Dummy toolkit
def search_tool(query):
    print(f"[ToolKit] search_tool query: {query}")
    return f"Search results for '{query}'"

def weather_tool(location):
    print(f"[ToolKit] weather_tool location: {location}")
    return f"Weather in {location}: Sunny, 25°C"

toolkit = {
    "search_tool": search_tool,
    "weather_tool": weather_tool
}

# 构建 ActionSystem
memory = DummyMemory()
world_model = DummyWorldModel()
transition_model = DummyTransitionModel()
correction_model = DummyCorrectionModel()
cognition_module = DummyCognitionModule()
planner = DummyPlanner()
reasoner = None
perception = DummyPerception()

action_system = ActionSystem(
    memory=memory,
    world_model=world_model,
    transition_model=transition_model,
    correction_model=correction_model,
    cognition_module=cognition_module,
    planner=planner,
    reasoner=reasoner,
    perception=perception
)

# 运行 demo
task_id = "TASK-001"
goal = "Test single agent loop + tool use"

action_system.run_task(task_id, goal, toolkit=toolkit)
