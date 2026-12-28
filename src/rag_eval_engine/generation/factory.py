"""Construct the configured generator."""

from __future__ import annotations

import math

from rag_eval_engine.generation.base import Generator
from rag_eval_engine.generation.extractive import ExtractiveGenerator
from rag_eval_engine.generation.remote import OllamaGenerator, OpenAIGenerator
from rag_eval_engine.retrieval.reader import Reader
from rag_eval_engine.settings import Settings

# Chosen by evals/tune_refusal.py on the tuning questions. The scales differ: without a model,
# confidence is word coverage; with one, it is the reader's logit. Hosted embedders are not
# calibrated, so with them the extractive generator always answers.
MIN_CONFIDENCE = {"hash": 0.42, "local": -0.58}


def build_generator(settings: Settings, reader: Reader | None) -> Generator:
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
    provider = settings.embedding_provider
    confidence = settings.answer_min_confidence
    return ExtractiveGenerator(
        reader,
        min_confidence=(
            MIN_CONFIDENCE.get(provider, -math.inf) if confidence is None else confidence
        ),
    )
