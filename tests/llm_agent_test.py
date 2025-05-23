from agents.llm_agent import LLMEmbeddedAgent


def main() -> None:
    # Initialize the agent; customize system_prompt/model
    planner = LLMEmbeddedAgent(
        name="Planner",
        system_prompt="You are a concise, helpful AI assistant."
    )

    # First conversation - no history
    q1 = "I'll explain what a vector database is in one sentence."
    a1 = planner.run(q1)

    print("=== Round 1 ===")
    print("👤 USER :", q1)
    print("🤖 AGENT:", a1)

    # The second dialogue - the memory of the first round will be retrieved (k=3)
    q2 = "So what scenarios are vector databases generally used in?"
    a2 = planner.run(q2)

    print("\n=== Round 2 ===")
    print("👤 USER :", q2)
    print("🤖 AGENT:", a2)


if __name__ == "__main__":
    main()

