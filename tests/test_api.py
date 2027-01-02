import pytest
from fastapi.testclient import TestClient

from rag_eval_engine.api.app import create_app
from rag_eval_engine.settings import Settings


def test_health_ready_and_metrics(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert "X-Request-ID" in health.headers

    ready = client.get("/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["backend"] == "memory"
    assert body["documents"] >= 10

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "rag_up 1" in metrics.text
    assert "rag_http_requests_total" in metrics.text


def test_document_crud_and_idempotent_upsert(client: TestClient) -> None:
    payload = {
        "source": "custom-runbook.md",
        "title": "Custom runbook",
        "content": "# Custom\n\nWidgets must be calibrated every 12 hours.",
        "media_type": "text/markdown",
    }
    created = client.post("/api/documents", json=payload)
    assert created.status_code == 200
    body = created.json()
    assert body["created"] is True
    document_id = body["document"]["id"]

    skipped = client.post("/api/documents", json=payload)
    assert skipped.json()["skipped"] is True

    listed = client.get("/api/documents")
    sources = {item["source"] for item in listed.json()["documents"]}
    assert "custom-runbook.md" in sources

    fetched = client.get(f"/api/documents/{document_id}")
    assert fetched.status_code == 200
    assert fetched.json()["chunks"]

    deleted = client.delete(f"/api/documents/{document_id}")
    assert deleted.status_code == 200
    missing = client.get(f"/api/documents/{document_id}")
    assert missing.status_code == 404


def test_query_returns_citations_and_scores(client: TestClient) -> None:
    response = client.post(
        "/api/query",
        json={"query": "How often must Helios API keys be rotated?", "k": 5},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["retrieved"]
    assert body["retrieved"][0]["source"] == "authentication.md"
    assert "bm25_score" in body["retrieved"][0]
    assert "vector_score" in body["retrieved"][0]
    assert "rrf_score" in body["retrieved"][0]
    assert "[1]" in body["answer"]
    assert body["citation_verification"]["hallucinated_indices"] == []
    assert body["groundedness"] > 0.5


def test_query_stream_emits_sse_events(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/api/query/stream",
        json={"query": "What HTTP status is returned when the rate limit is exhausted?", "k": 4},
    ) as response:
        assert response.status_code == 200
        text = "".join(response.iter_text())
    assert "event: retrieval" in text
    assert "event: token" in text
    assert "event: verification" in text
    assert "event: done" in text
    assert "429" in text


def test_eval_run_and_latest(client: TestClient) -> None:
    missing = client.get("/api/eval/latest")
    assert missing.status_code == 200
    assert missing.json()["available"] is False
    run = client.post("/api/eval/run", json={"k": 5})
    assert run.status_code == 200
    report = run.json()
    assert report["n"] == 100
    assert report["gate"]["passed"], report["gate"]
    latest = client.get("/api/eval/latest")
    assert latest.status_code == 200
    assert latest.json()["run_id"] == report["run_id"]


def test_index_serves_dashboard(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "RAG Eval Engine" in response.text
    assert "Eval harness" in response.text


def test_a_missing_model_service_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
    with TestClient(create_app(Settings())) as client:
        whole = client.post("/api/query", json={"query": "How often are keys rotated?"})
        streamed = client.post("/api/query/stream", json={"query": "How often are keys rotated?"})
    assert whole.status_code == 503
    assert "127.0.0.1:9" in whole.json()["detail"]
    assert "event: error" in streamed.text and "127.0.0.1:9" in streamed.text
