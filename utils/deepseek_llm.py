"""
@File: deepseek_llm$.py
@Author: 10045
@Date: 2025/7/7
@Description: Brief description of this module's purpose.
"""
# -*- coding: utf-8 -*-

# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Standard Library ==========
from typing import Optional, List, Any
from types import SimpleNamespace

# ========== Third-Party Packages ==========
from langchain.llms.base import LLM
from openai import OpenAI
from openai.types.chat import (
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
    ChatCompletionMessageParam,
)

# ===================================================================
#                              UTILS & TYPES
# ===================================================================
class LLMResponse:
    def __init__(self, content: str):
        self.content = content
    def __str__(self):
        return self.content

# ===================================================================
#                             CLASS: ClassName
# ===================================================================
class DeepSeekLLM(LLM):
    model_name: str = "TheBloke/deepseek-llm-7B-chat-AWQ"
    base_url: str = "http://192.168.0.42:8000/v1"
    api_key: str = "EMPTY"

    # ------------------------------------------------------------------ #
    #                       Constructor
    # ------------------------------------------------------------------ #
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    @property
    def _llm_type(self) -> str:
        return "deepseek-vllm"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, system_message: Optional[str] = None,
              **kwargs: Any) -> Any:
        sys_msg = system_message or "You are a professional assistant who provides concise and precise summaries. Please answer in English"
        messages: List[ChatCompletionMessageParam] = [
            ChatCompletionSystemMessageParam(
                role="system",
                content=sys_msg
            ),
            ChatCompletionUserMessageParam(
                role="user",
                content=prompt
            ),
        ]
        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
        )
        content_text = response.choices[0].message.content
        return content_text
