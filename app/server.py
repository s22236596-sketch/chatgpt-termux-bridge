import hmac
import json
import os
import resource
import threading
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional

import psutil
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from llama_cpp import Llama

MODEL_PATH = os.getenv("MODEL_PATH", "models/qwen2.5-7b-instruct-q4_k_m.gguf")
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
API_KEY = os.getenv("API_KEY", "")
N_CTX = int(os.getenv("N_CTX", "4096"))
N_THREADS = int(os.getenv("N_THREADS", str(max(1, (os.cpu_count() or 2) - 1))))
N_BATCH = int(os.getenv("N_BATCH", "256"))

HINGLISH_SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a helpful AI assistant. Understand English and Roman Hindi (Hinglish). "
    "Reply naturally in Hinglish by default, using English for technical terms when useful. "
    "Switch fully to English when the user asks. Explain complex technical topics simply. "
    "You do not have direct access to files, shells, networks, or MCP tools; clearly say "
    "when an external tool is needed instead of pretending to have used one.",
)

app = FastAPI(title="Qwen2.5-7B-Instruct API", version="1.0.0")
_load_started = time.perf_counter()
_model_error: Optional[str] = None
_model: Optional[Llama] = None
_last_request: Dict[str, Any] = {}
_model_lock = threading.Lock()
_process = psutil.Process()


def _memory_metrics() -> Dict[str, int]:
    return {
        "process_rss_bytes": _process.memory_info().rss,
        "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
    }

try:
    _model = Llama(
        model_path=MODEL_PATH,
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        n_batch=N_BATCH,
        chat_format="chatml-function-calling",
        verbose=False,
    )
except Exception as exc:  # surfaced by /health rather than hiding startup failure
    _model_error = f"{type(exc).__name__}: {exc}"
_model_load_seconds = time.perf_counter() - _load_started


class Message(BaseModel):
    role: str
    content: Any


class ChatRequest(BaseModel):
    model: str = MODEL_ID
    messages: List[Message]
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(256, ge=1, le=8192)
    stream: bool = False
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    stop: Optional[List[str]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    response_format: Optional[Dict[str, Any]] = None


def _check_auth(authorization: Optional[str], x_api_key: Optional[str]) -> None:
    if not API_KEY:
        raise HTTPException(status_code=503, detail="API_KEY is not configured")
    supplied = x_api_key or ""
    if authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not hmac.compare_digest(supplied, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")


def _messages(req: ChatRequest) -> List[Dict[str, str]]:
    messages = [{"role": "system", "content": HINGLISH_SYSTEM_PROMPT}]
    messages.extend({"role": m.role, "content": m.content} for m in req.messages)
    return messages


def _usage(prompt_tokens: int, completion_tokens: int) -> Dict[str, int]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


@app.get("/health")
def health() -> JSONResponse:
    ready = _model is not None
    memory = psutil.virtual_memory()
    payload = {
        "status": "ok" if ready else "error",
        "ready": ready,
        "model": MODEL_ID,
        "quantization": "GGUF Q4_K_M",
        "runtime": "llama.cpp via llama-cpp-python",
        "context_size": N_CTX,
        "n_threads": N_THREADS,
        "model_load_seconds": round(_model_load_seconds, 3),
        "cpu_count": os.cpu_count() or 1,
        "system_cpu_percent": psutil.cpu_percent(interval=None),
        "system_memory_total_bytes": memory.total,
        "system_memory_available_bytes": memory.available,
        **_memory_metrics(),
        "last_request": _last_request or None,
    }
    if _model_error:
        payload["error"] = _model_error
    return JSONResponse(payload, status_code=200 if ready else 503)


@app.get("/v1/models")
def models(authorization: Optional[str] = Header(default=None), x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _check_auth(authorization, x_api_key)
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "Qwen"}]}


def _validate_request(req: ChatRequest) -> None:
    if req.model != MODEL_ID:
        raise HTTPException(status_code=404, detail=f"Model not found: {req.model}")
    if req.max_tokens > N_CTX:
        raise HTTPException(status_code=400, detail=f"max_tokens must not exceed configured context size ({N_CTX})")
    if _model is None:
        raise HTTPException(status_code=503, detail={"message": "Model failed to load", "error": _model_error})


def _model_request(req: ChatRequest, stream: bool) -> Any:
    _validate_request(req)
    kwargs: Dict[str, Any] = {
        "messages": _messages(req),
        "temperature": req.temperature,
        "top_p": req.top_p,
        "max_tokens": req.max_tokens,
        "stop": req.stop,
        "stream": stream,
    }
    if req.tools is not None:
        kwargs["tools"] = req.tools
    if req.tool_choice is not None:
        kwargs["tool_choice"] = req.tool_choice
    if req.response_format is not None:
        kwargs["response_format"] = req.response_format
    return _model.create_chat_completion(**kwargs)


def _completion(req: ChatRequest) -> Dict[str, Any]:
    _validate_request(req)
    started = time.perf_counter()
    with _model_lock:
        _process.cpu_percent(interval=None)
        result = _model_request(req, stream=False)
    elapsed = max(time.perf_counter() - started, 1e-9)
    process_cpu_percent = _process.cpu_percent(interval=None)
    choice = result["choices"][0]
    message = choice["message"]
    text = message.get("content") or ""
    completion_tokens = int(result.get("usage", {}).get("completion_tokens", max(1, len(text.split()))))
    memory_metrics = _memory_metrics()
    _last_request.update({"elapsed_seconds": round(elapsed, 3), "tokens_per_second": round(completion_tokens / elapsed, 3), "completion_tokens": completion_tokens, "process_cpu_percent": process_cpu_percent, **memory_metrics, "system_cpu_percent": psutil.cpu_percent(interval=None)})
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{"index": 0, "message": message, "finish_reason": choice.get("finish_reason", "stop")}],
        "usage": result.get("usage", _usage(0, completion_tokens)),
        "metrics": {"elapsed_seconds": round(elapsed, 3), "tokens_per_second": round(completion_tokens / elapsed, 3), "process_cpu_percent": process_cpu_percent, **memory_metrics},
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest, authorization: Optional[str] = Header(default=None), x_api_key: Optional[str] = Header(default=None)):
    _check_auth(authorization, x_api_key)
    _validate_request(req)
    if req.stream:
        # Stream chunks from the llama.cpp iterator while preserving OpenAI SSE shape.
        def events() -> Iterable[str]:
            response_id = "chatcmpl-" + uuid.uuid4().hex
            with _model_lock:
                stream = _model_request(req, stream=True)
                for chunk in stream:
                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    data = {"id": response_id, "object": "chat.completion.chunk", "created": int(time.time()), "model": MODEL_ID, "choices": [{"index": 0, "delta": delta, "finish_reason": chunk.get("choices", [{}])[0].get("finish_reason")}]}
                    yield "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")
    return _completion(req)
