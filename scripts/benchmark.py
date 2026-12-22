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
HEADERS = {"Authorization": f"Bearer {KEY}"}
TIMEOUT = (30, 900)


def complete(messages, **options):
    response = requests.post(
        f"{BASE}/v1/chat/completions",
        headers=HEADERS,
        json={"messages": messages, "temperature": 0.2, "max_tokens": 256, **options},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


health_response = requests.get(f"{BASE}/health", timeout=30)
health_response.raise_for_status()
health = health_response.json()
if not health.get("ready"):
    raise RuntimeError(f"Model did not load: {health}")
models_response = requests.get(f"{BASE}/v1/models", headers=HEADERS, timeout=30)
models_response.raise_for_status()

results = []
for prompt in PROMPTS:
    started = time.perf_counter()
    payload = complete([{"role": "user", "content": prompt}])
    elapsed = time.perf_counter() - started
    choice = payload["choices"][0]
    text = choice["message"].get("content") or ""
    usage = payload.get("usage", {})
    results.append({
        "prompt": prompt,
        "response": text,
        "latency_seconds": round(elapsed, 3),
        "completion_tokens": usage.get("completion_tokens"),
        "tokens_per_second": payload.get("metrics", {}).get("tokens_per_second"),
        "process_cpu_percent": payload.get("metrics", {}).get("process_cpu_percent"),
        "process_rss_bytes": payload.get("metrics", {}).get("process_rss_bytes"),
        "process_peak_rss_bytes": payload.get("metrics", {}).get("process_peak_rss_bytes"),
        "finish_reason": choice.get("finish_reason"),
    })

# Include an actual JSON formatting example: the exact requested prompt has no
# JSON payload, so it can only test whether the model asks for the missing data.
json_text = complete(
    [{"role": "user", "content": 'Format this JSON correctly: {"name":"Asha","age":22,"skills":["Python",]}' }],
    response_format={"type": "json_object"},
    max_tokens=128,
)["choices"][0]["message"].get("content") or ""
try:
    parsed_json = json.loads(json_text)
    json_test = {"passed": isinstance(parsed_json, dict), "response": json_text, "parsed": parsed_json}
except json.JSONDecodeError as exc:
    json_test = {"passed": False, "response": json_text, "error": str(exc)}

# A forced, side-effect-free function call tests only the model/API contract.
# No function is executed here; the calling agent must run approved tools.
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]
tool_payload = complete(
    [{"role": "user", "content": "Get the weather in Delhi."}],
    tools=tools,
    tool_choice={"type": "function", "function": {"name": "get_weather"}},
    max_tokens=128,
)
tool_message = tool_payload["choices"][0]["message"]
tool_calls = tool_message.get("tool_calls") or []
tool_test = {
    "passed": bool(tool_calls),
    "tool_calls": tool_calls,
    "note": "The API returns tool requests; the caller must execute tools and return their results.",
}

stream_response = requests.post(
    f"{BASE}/v1/chat/completions",
    headers=HEADERS,
    json={"messages": [{"role": "user", "content": PROMPTS[0]}], "max_tokens": 32, "stream": True},
    timeout=TIMEOUT,
)
stream_response.raise_for_status()
streaming_passed = "data:" in stream_response.text and "[DONE]" in stream_response.text

out = {
    "health": health,
    "models": models_response.json(),
    "hinglish_prompts": results,
    "json_structured_output": json_test,
    "function_calling": tool_test,
    "streaming": {"passed": streaming_passed},
    "capability_boundary": "No file, shell, network, or MCP tool executes inside this model server.",
}
Path("benchmark-results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
print(json.dumps(out, ensure_ascii=False, indent=2))
if not streaming_passed:
    raise RuntimeError("SSE streaming response did not complete")
