# ========== Standard Library ==========
import logging
from typing import Callable, Dict, Any
logger = logging.getLogger(__name__)

# ===================================================================
#                             CLASS: ActionSystem
# ===================================================================
class ActionSystem:
    def __init__(
            self,
            toolkit: Dict[str, Callable[..., Any]],
            action_registry: Dict[str, Callable[..., Any]],
    ):
        """Initialize the ActionSystem, which integrates action nodes and tool nodes.

        Args:
            toolkit (Optional[dict]): A dictionary of available tools. Defaults to an empty dict.
            action_registry (Optional[dict]): A dictionary of registered actions, potentially hierarchical. Defaults to an empty dict.
        """
        self.toolkit = toolkit or {}
        self.action_registry = action_registry or {}
        logger.info(f"[ActionSystem] Initialized with {len(self.toolkit)} tools and {len(self.action_registry)} actions.")

    @staticmethod
    def create_actions_from_capabilities(capabilities: list[str]) -> dict:
        logger.info(f"[ActionSystem] Creating actions from capabilities: {capabilities}")
        actions = {}

        for cap in capabilities:
            def action_fn(**kwargs):
                logger.info(f"⚡️ [Action] Performing capability: {cap} with params: {kwargs}")
                return f"{cap.capitalize()} action executed with params {kwargs}"

            # noinspection PyUnresolvedReferences
            actions[cap] = (lambda cap=cap: lambda **kwargs: action_fn(**kwargs))()
            logger.debug(f"[ActionSystem] Created action for capability: '{cap}'")
        logger.info(f"[ActionSystem] Total actions created: {len(actions)}")
        return actions

    def execute_action(self, action_step: str, params: dict = None) -> dict:
        """Execute a specific action by looking it up in the action registry and invoking it.

        Args:
            action_step (str): The name of the action to execute.
            params (dict, optional): A dictionary of parameters to pass to the action. Defaults to None.

        Returns:
            dict: A result dictionary containing a success flag and either the output or an error message.
        """
        logger.info(f"[ActionSystem] Executing action: {action_step} with params: {params}")

        if action_step in self.action_registry:
            try:
                result_data = self.action_registry[action_step](**(params or {}))
                logger.debug(f"[ActionSystem] Action '{action_step}' executed successfully. Output: {result_data}")
                result = {"success": True, "output": result_data}
            except Exception as e:
                logger.error(f"[ActionSystem] Error during action '{action_step}': {e}", exc_info=True)
                result = {"success": False, "error": str(e)}
        else:
            logger.warning(f"[ActionSystem] Action '{action_step}' not found in registry.")
            result = {"success": False, "error": "Action not found in registry"}

        return result

    def use_tools(self, tool_requests: list) -> list:
        """Call and execute a set of tools from the toolkit.

        Args:
            tool_requests (list): A list of tool request dictionaries. Each dictionary should contain a "tool" key and optional "params" key.

        Returns:
            list: A list of result dictionaries for each tool invocation, containing tool name, parameters, and either result or error message.
        """
        logger.info(f"[ActionSystem] Using tools: {tool_requests}")

        results = []
        for tool_req in tool_requests:
            tool_name = tool_req.get("tool")
            params = tool_req.get("params", {})

            logger.debug(f"[ActionSystem] Invoking tool: '{tool_name}' with params: {params}")

            if tool_name in self.toolkit:
                try:
                    result = self.toolkit[tool_name](**params)
                    logger.debug(f"[ActionSystem] Tool '{tool_name}' executed successfully. Result: {result}")
                    results.append({"tool": tool_name, "params": params, "result": result})
                except Exception as e:
                    logger.error(f"[ActionSystem] Error during tool '{tool_name}': {e}", exc_info=True)
                    results.append({"tool": tool_name, "params": params, "error": str(e)})
            else:
                logger.warning(f"[ActionSystem] Tool '{tool_name}' not found.")
                results.append({"tool": tool_name, "params": params, "error": "Tool not found"})
        logger.info(f"[ActionSystem] Tool usage completed with {len(results)} results.")
        return results
