"""
@File: test_working_memory$.py
@Author: 10045
@Date: 2025/7/6
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import asyncio

# ========== Third-Party Packages ==========
from langchain_openai import ChatOpenAI

# ========== Internal Application Modules ==========
from src.agents_modules.memory.working_memory import WorkingMemory
from src.agents_modules.profiling import Profile

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
class MockLLM:
    def __init__(self):
        pass

    def __call__(self, prompt: str) -> str:
        return f"[Summary] {prompt[:50]}... (mock summarized)"

    async def ainvoke(self, *args, **kwargs):
        return self.__call__(kwargs.get('input', ''))

    def invoke(self, *args, **kwargs):
        return self.__call__(kwargs.get('input', ''))

# ===================================================================
#                             MAIN
# ===================================================================
async def main():
    mock_llm = MockLLM()

    wm = WorkingMemory(
        agent_id="test_agent",
        session_id="test_session",
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    )

    wm.add_dialogue("user", "Hello, this is a test message from user.")
    wm.add_dialogue("assistant", "Got it, this is a response from assistant.")
    wm.add_scratchpad("Intermediate calculation step 1.")
    wm.add_profile(Profile.default())

    print("==== get_history() ====")
    print(wm.get_history())

    print("==== get_scratchpad() ====")
    print(wm.get_scratchpad())

    input_data = {
        "input": "What should I do next?",
        "extra_param": "for testing"
    }
    state = await wm.runnable_history_node.ainvoke(
        input_data,
        config={"configurable": {"session_id": wm.session_id}}
    )

    print("==== RunnableWithMessageHistory return state ====")
    print(state["history_prompt"])
    print("memory keys:", list(state.keys()))

    print("==== snapshot() ====")
    snapshot_items = wm.snapshot()
    for item in snapshot_items:
        print(item.to_summary_line())

    wm.dump_to_file()
    wm.clear()
    wm.restore_from_file()

if __name__ == "__main__":
    asyncio.run(main())