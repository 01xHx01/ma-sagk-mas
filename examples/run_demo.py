from agents.general_agent import GeneralAgent

agent = GeneralAgent(name="demo-agent")

graph = agent.define_graph().compile()

input_data = {
    "category": "user_input",
    "text": "I want to plan a trip to Hangzhou this weekend. Can you help?",
    "goal": "plan a weekend trip to Hangzhou",
    "toolkit": {
        "search_tool": lambda q: f"Searching: {q}",
        "weather_tool": lambda loc: f"Weather in {loc} is sunny"
    },
    "continue": True
}

result = graph.invoke(input_data)

print("Final output state:")
print(result)
