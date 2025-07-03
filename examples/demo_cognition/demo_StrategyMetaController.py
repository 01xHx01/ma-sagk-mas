import os
import random
from dotenv import load_dotenv
from pprint import pprint

from agents_modules.cognition.reasoning_meta_strategy_controller import StrategyMetaControllerV2

# ========= Load .env and get OpenAI Key =========
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise EnvironmentError("❌ Please set OPENAI_API_KEY in your .env file.")

# ========= Minimal OpenAI LLM Wrapper =========
from openai import OpenAI
from openai.types.chat import (
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

class OpenAILLM:
    def __init__(self, model="gpt-3.5-turbo"):
        self.model = model
        self.client = OpenAI()

    def predict(self, prompt: str) -> str:
        try:
            messages: list = [
                ChatCompletionSystemMessageParam(role="system", content="You classify user input into context labels."),
                ChatCompletionUserMessageParam(role="user", content=prompt),
            ]
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.3,
            )
            return response.choices[0].message.content.strip().lower()
        except Exception as e:
            print("LLM Error:", e)
            return "default"

# ========= Available Reasoners =========
dummy_reasoners = {
    "cot": object,
    "tot": object,
    "verify": object,
    "react": object,
    "best_of_n": object,
    "multi_chain_compare": object,
}

# ========= Simulated Observations =========
observations = [
    "Solve this complex math problem step by step.",
    "Search for the capital of Japan on the web.",
    "Fix the bug in the Python code that raises an exception.",
    "Compose a tweet about recent AI breakthroughs.",
    "Extract structured data from this text paragraph.",
]

# ========= Run Real LLM Demo =========
def run_llm_demo():
    controller = StrategyMetaControllerV2(
        llm=OpenAILLM(),
        reasoner_map=dummy_reasoners,
        cfg_path="meta_strategy_llm_demo.json"
    )

    for obs in observations:
        print(f"\n🔍 New Observation:\n{obs}")
        controller.on_observation(obs)
        strategy = controller.select()
        print(f"🎯 Selected Strategy: {strategy}")

        # Simulate reward based on task type
        if "math" in obs.lower():
            reward = random.uniform(0.7, 1.0)
        elif "bug" in obs.lower() or "fix" in obs.lower():
            reward = random.uniform(0.0, 0.3)
        elif "search" in obs.lower():
            reward = random.uniform(0.3, 0.6)
        else:
            reward = random.uniform(-0.2, 0.5)

        print(f"💰 Reward: {reward:.2f}")
        controller.on_result(strategy, reward)

    print("\n📊 Final Config Snapshot:")
    pprint(controller.cfg)

    print("\n📈 Strategy Stats:")
    pprint(controller.report()["stats"])

if __name__ == "__main__":
    run_llm_demo()
