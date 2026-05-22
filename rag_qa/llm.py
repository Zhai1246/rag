from typing import Protocol

import requests
from openai import OpenAI

from rag_qa.config import Settings


class LLM(Protocol):
    def generate(self, prompt: str) -> str:
        pass


class OpenAILLM:
    def __init__(self, api_key: str, model: str) -> None:
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        content = response.choices[0].message.content
        return content.strip() if content else ""


class OllamaLLM:
    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        return str(response.json().get("response", "")).strip()


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("缺少 OPENAI_API_KEY")
        return OpenAILLM(settings.openai_api_key, settings.openai_model)
    if settings.llm_provider == "ollama":
        return OllamaLLM(settings.ollama_base_url, settings.ollama_model)
    raise ValueError(f"不支持的 LLM provider: {settings.llm_provider}")
