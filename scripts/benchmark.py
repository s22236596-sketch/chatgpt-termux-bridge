import json
import os
import time
from pathlib import Path

import requests

BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")
KEY = os.environ["API_KEY"]
PROMPTS = [
    "Bhai mujhe Python coding sikhao.",
    "Mere Termux mein ek file create karo, iska code samjhao.",
    "Explain how an AI agent uses MCP tools.",
    "Ek professional website ka backend code likho.",
    "Is JSON ko correctly format karo.",
]
headers = {"Authorization": f"Bearer {KEY}"}
health = requests.get(f"{BASE}/health", timeout=30)
health.raise_for_status()
models = requests.get(f"{BASE}/v1/models", headers=headers, timeout=30)
models.raise_for_status()
results = []
for prompt in PROMPTS:
    started = time.perf_counter()
    response = requests.post(f"{BASE}/v1/chat/completions", headers=headers, json={"messages": [{"role": "user", "content": prompt}], "temperature": 0.2, "max_tokens": 96}, timeout=600)
    response.raise_for_status()
    payload = response.json()
    elapsed = time.perf_counter() - started
    text = payload["choices"][0]["message"]["content"]
    usage = payload.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0)
    results.append({"prompt": prompt, "response_preview": text[:500], "latency_seconds": round(elapsed, 3), "completion_tokens": completion_tokens, "tokens_per_second": round(completion_tokens / elapsed, 3) if completion_tokens else None})
stream = requests.post(f"{BASE}/v1/chat/completions", headers=headers, json={"messages": [{"role": "user", "content": PROMPTS[0]}], "max_tokens": 32, "stream": True}, timeout=600)
stream.raise_for_status()
assert "data:" in stream.text
out = {"health": health.json(), "models": models.json(), "tests": results, "streaming": "passed"}
Path("benchmark-results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
print(json.dumps(out, ensure_ascii=False, indent=2))
