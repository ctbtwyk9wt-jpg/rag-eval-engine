from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from rag_eval_engine.api.app import create_app
from rag_eval_engine.settings import Settings, reset_settings_cache


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("BACKEND", "memory")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    monkeypatch.setenv("AUTO_INGEST_SAMPLE_DOCS", "true")
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    reset_settings_cache()
    yield
    reset_settings_cache()


@pytest.fixture
def settings() -> Settings:
    reset_settings_cache()
    return Settings()


@pytest.fixture
def client() -> Iterator[TestClient]:
    reset_settings_cache()
    app = create_app(Settings())
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def pytest_configure() -> None:
    os.environ.setdefault("BACKEND", "memory")
    os.environ.setdefault("EMBEDDING_PROVIDER", "hash")
    os.environ.setdefault("LLM_PROVIDER", "extractive")
