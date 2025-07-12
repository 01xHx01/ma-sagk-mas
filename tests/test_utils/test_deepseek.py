"""
@File: test_deepseek$.py
@Author: 10045
@Date: 2025/7/7
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from typing import TypedDict, List

# ========== Third-Party Packages ==========
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from utils.deepseek_llm import DeepSeekLLM
from openai import OpenAI
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)
from langgraph.graph import StateGraph

# ===================================================================
#                             ENVIRONMENT & INITIALIZATION
# ===================================================================
client = OpenAI(base_url="http://192.168.0.42:8000/v1", api_key="EMPTY")

# ===================================================================
#                             MAIN
# ===================================================================
messages: List[ChatCompletionMessageParam] = [
    ChatCompletionSystemMessageParam(role="system", content="You are a professional assistant who provides concise and precise summaries."),
    ChatCompletionUserMessageParam(role="user", content="Please summarize the following text and extract the main points: DeepSeek is a leading large language model solution provider in China...")
]

response = client.chat.completions.create(
    model="TheBloke/deepseek-llm-7B-chat-AWQ",
    messages=messages,
)

print("✅ OpenAI raw client result:", response.choices[0].message.content)

# ========================
# ⚡ LangChain example
# ========================
llm = DeepSeekLLM()

prompt = PromptTemplate(
    template="Please summarize the following text in English: {text}",
    input_variables=["text"]
)

chain = prompt | llm

result = chain.invoke({"text": "DeepSeek is a leading large language model solution provider in China..."})
print("✅ LangChain result:", result)

# ========================
# 🔗 LangGraph example
# ========================
class GraphState(TypedDict):
    text: str

graph = StateGraph(state_schema=GraphState)

def summarize_node(state: GraphState) -> GraphState:
    content = state["text"]
    summary = llm.invoke(content)
    return {"text": summary}

graph.add_node("summarize", summarize_node)
graph.set_entry_point("summarize")
compiled_graph = graph.compile()

result = compiled_graph.invoke({"text": "Please answer in English.DeepSeek is a leading large language model solution provider in China..."})
print("✅ LangGraph result:", result)