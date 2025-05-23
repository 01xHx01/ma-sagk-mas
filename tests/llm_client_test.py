from utils.llm_client import LLMClient


def main() -> None:
    llm = LLMClient(model="gpt-4o")          # 若有需要可换成 gpt-4o-mini 等
    system_prompt = "You are a helpful, concise assistant."
    user_input    = "Introduce Neo4j in one sentence."

    answer = llm.chat(system_prompt, user_input)

    print("👤 USER :", user_input)
    print("🤖 LLM  :", answer)


if __name__ == "__main__":
    main()