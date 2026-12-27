"""Construct the configured generator."""

from __future__ import annotations

from rag_eval_engine.generation.base import Generator
from rag_eval_engine.generation.extractive import ExtractiveGenerator
from rag_eval_engine.generation.remote import OllamaGenerator, OpenAIGenerator
from rag_eval_engine.settings import Settings


def build_generator(settings: Settings) -> Generator:
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return OpenAIGenerator(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_chat_model,
            timeout=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "ollama":
        return OllamaGenerator(
            base_url=settings.ollama_base_url,
            model=settings.ollama_chat_model,
            timeout=settings.llm_timeout_seconds,
        )
    return ExtractiveGenerator()
