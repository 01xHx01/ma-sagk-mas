
# tool_use_node.py

def tool_use_node(toolkit, memory, world_model, step, tool_requests):
    print(f"[ToolUseNode] Step {step}, tool_requests: {tool_requests}")

    results = []
    for tool_req in tool_requests:
        tool_name = tool_req.get("tool")
        params = tool_req.get("params", {})

        if tool_name in toolkit:
            result = toolkit[tool_name](**params)
            results.append({
                "tool": tool_name,
                "params": params,
                "result": result
            })

            # Update memory
            memory.append_scratchpad(f"[ToolUseNode] {tool_name}({params}) → {result}")
            memory.write_event({
                "type": "tool_use",
                "tool": tool_name,
                "params": params,
                "result": result
            })

            # Update world model
            obs_feedback = {"tool_result": result}
            world_model.update_state(obs_feedback)
        else:
            results.append({
                "tool": tool_name,
                "error": "Tool not found"
            })

    print(f"[ToolUseNode] Results: {results}")

    return results
