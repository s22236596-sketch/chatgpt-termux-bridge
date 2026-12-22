import os

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("API_KEY", "test-secret")
os.environ.setdefault("MODEL_PATH", os.environ.get("MODEL_PATH", "models/qwen2.5-7b-instruct-q4_k_m.gguf"))

from app.server import app  # noqa: E402

client = TestClient(app)


def test_health_reports_model_state():
    response = client.get("/health")
    assert response.status_code in (200, 503)
    body = response.json()
    assert body["model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert body["quantization"] == "GGUF Q4_K_M"


def test_auth_is_required():
    assert client.get("/v1/models").status_code == 401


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
