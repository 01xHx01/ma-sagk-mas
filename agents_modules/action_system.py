class ActionSystem:
    def execute(self, action_dict):
        # Simple example: direct echo
        if "error" in action_dict.get("raw", "").lower():
            return {"error": "invalid action", "reward": -1}
        return {"status": "ok", "reward": 1, "echo": action_dict}