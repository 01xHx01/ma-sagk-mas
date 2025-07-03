from agents_modules.action_system.action_system_base import ActionSystem

def move_arm(direction: str, distance: float):
    return f"Arm moved {distance} units to {direction}"


def pick_object(object_name: str):
    return f"Picked up {object_name}"

def search_tool(query: str):
    return f"Search results for '{query}'"


def weather_tool(location: str):
    return f"Weather in {location}: Sunny"

action_registry = {
    "move_arm": move_arm,
    "pick_object": pick_object
}

toolkit = {
    "search_tool": search_tool,
    "weather_tool": weather_tool
}

system = ActionSystem(toolkit=toolkit, action_registry=action_registry)

action_result = system.execute_action("move_arm", {"direction": "left", "distance": 5.0})
print("Action Result:", action_result)

tool_requests = [
    {"tool": "search_tool", "params": {"query": "robotics news"}},
    {"tool": "weather_tool", "params": {"location": "Tokyo"}}
]
tool_results = system.use_tools(tool_requests)
print("Tool Results:", tool_results)
