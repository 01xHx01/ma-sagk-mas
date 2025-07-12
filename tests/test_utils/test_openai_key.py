"""
@File: test_openai_key$.py
@Author: 10045
@Date: 2025/7/4
@Description: Simple standalone demo to verify OpenAI key and LLM connectivity.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
import asyncio

# ========== Third-Party Packages ==========
from langchain_openai import ChatOpenAI

# ===================================================================
#                             MAIN
# ===================================================================
async def test_llm():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Please summarize: Line 3 reports a vibration spike at 12 mm/s, exceeding normal limit of 8 mm/s. Downtime is at 20%."}
    ]

    result = await llm.ainvoke(messages)

    print("✅ LLM Response:")
    print(result)

if __name__ == "__main__":
    asyncio.run(test_llm())