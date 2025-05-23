from openai import OpenAI
from config import get_settings

_cfg = get_settings()

class LLMClient:
    """Lightweight package, replacing with any model compatible with chat interfaces"""
    def __init__(self, model: str = "gpt-4o"):
        self._model = model
        self._client = OpenAI(api_key=_cfg.openai_api_key)

    def chat(self, system: str, user: str, context: list[str] | None = None) -> str:
        msgs = [{"role": "system", "content": system}]
        if context:
            msgs.extend({"role": "assistant", "content": c} for c in context)
        msgs.append({"role": "user", "content": user})
        rsp = self._client.chat.completions.create(model=self._model, messages=msgs)
        return rsp.choices[0].message.content.strip()
