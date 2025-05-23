from agents.graph_agent import GraphAgent

def main() -> None:
    graphie = GraphAgent(name="Graphie")

    question = "which part does robot belong to?"
    answer   = graphie.run(question)

    print("🧑‍💻 Q:", question)
    print("🤖 A:", answer)


if __name__ == "__main__":
    main()


