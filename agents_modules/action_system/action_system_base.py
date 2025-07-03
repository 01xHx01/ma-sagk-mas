# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========

# ========== Third-Party Packages ==========

# ========== Internal Application Modules ==========

# ===================================================================
#                             Environment & default constants
# ===================================================================

# ===================================================================
#                              UTILS & TYPES
# ===================================================================

# ===================================================================
#                             CLASS: ActionSystem
# ===================================================================
class ActionSystem:
    def __init__(self, toolkit=None, action_registry=None):
        """Initialize the ActionSystem, which integrates action nodes and tool nodes.

        Args:
            toolkit (Optional[dict]): A dictionary of available tools. Defaults to an empty dict.
            action_registry (Optional[dict]): A dictionary of registered actions, potentially hierarchical. Defaults to an empty dict.
        """
        self.toolkit = toolkit or {}
        self.action_registry = action_registry or {}

    @staticmethod
    def create_actions_from_capabilities(capabilities: list[str]) -> dict:
        actions = {}

        for cap in capabilities:
            def action_fn(**kwargs):
                print(f"⚡️ [Action] Performing capability: {cap} with params: {kwargs}")
                return f"{cap.capitalize()} action executed with params {kwargs}"

            actions[cap] = (lambda cap=cap: lambda **kwargs: action_fn(**kwargs))()

        return actions

    def execute_action(self, action_step: str, params: dict = None) -> dict:
        """Execute a specific action by looking it up in the action registry and invoking it.

        Args:
            action_step (str): The name of the action to execute.
            params (dict, optional): A dictionary of parameters to pass to the action. Defaults to None.

        Returns:
            dict: A result dictionary containing a success flag and either the output or an error message.
        """
        print(f"[ActionSystem] Executing action: {action_step} with params: {params}")

        if action_step in self.action_registry:
            try:
                result_data = self.action_registry[action_step](**(params or {}))
                result = {"success": True, "output": result_data}
            except Exception as e:
                result = {"success": False, "error": str(e)}
        else:
            result = {"success": False, "error": "Action not found in registry"}

        return result

    def use_tools(self, tool_requests: list) -> list:
        """Call and execute a set of tools from the toolkit.

        Args:
            tool_requests (list): A list of tool request dictionaries. Each dictionary should contain a "tool" key and optional "params" key.

        Returns:
            list: A list of result dictionaries for each tool invocation, containing tool name, parameters, and either result or error message.
        """
        print(f"[ActionSystem] Using tools: {tool_requests}")

        results = []
        for tool_req in tool_requests:
            tool_name = tool_req.get("tool")
            params = tool_req.get("params", {})

            if tool_name in self.toolkit:
                try:
                    result = self.toolkit[tool_name](**params)
                    results.append({"tool": tool_name, "params": params, "result": result})
                except Exception as e:
                    results.append({"tool": tool_name, "params": params, "error": str(e)})
            else:
                results.append({"tool": tool_name, "params": params, "error": "Tool not found"})

        return results
