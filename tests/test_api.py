import os

import pytest
from fastapi.testclient import TestClient

os.environ["API_KEY"] = "test-secret"
os.environ.setdefault("MODEL_PATH", os.environ.get("MODEL_PATH", "models/qwen2.5-7b-instruct-q4_k_m.gguf"))

from app.server import app  # noqa: E402

client = TestClient(app)


def test_health_reports_model_state():
    response = client.get("/health")
    assert response.status_code in (200, 503)
    body = response.json()
    assert body["model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert body["quantization"] == "GGUF Q4_K_M"
    assert body["runtime"] == "llama.cpp via llama-cpp-python"
    assert body["context_size"] > 0
    assert body["system_memory_total_bytes"] > 0
    assert body["process_rss_bytes"] > 0


def test_auth_is_required():
    assert client.get("/v1/models").status_code == 401
    assert client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 401


def test_authenticated_model_list_and_model_validation():
    headers = {"Authorization": "Bearer test-secret"}
    models = client.get("/v1/models", headers=headers)
    assert models.status_code == 200
    assert models.json()["data"][0]["id"] == "Qwen/Qwen2.5-7B-Instruct"
    wrong_model = client.post("/v1/chat/completions", headers=headers, json={"model": "other-model", "messages": [{"role": "user", "content": "hi"}]})
    assert wrong_model.status_code == 404


@pytest.mark.skipif(not os.path.exists(os.environ["MODEL_PATH"]), reason="7B model not downloaded")
def test_real_chat_and_streaming():
    headers = {"Authorization": "Bearer test-secret"}
    request = {"messages": [{"role": "user", "content": "Bhai mujhe Python coding sikhao."}], "max_tokens": 32, "temperature": 0.2}
    response = client.post("/v1/chat/completions", headers=headers, json=request)
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"].strip()
    stream = client.post("/v1/chat/completions", headers=headers, json={**request, "stream": True})
    assert stream.status_code == 200
    assert "data:" in stream.text
    assert "[DONE]" in stream.text
