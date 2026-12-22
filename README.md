# Qwen2.5-7B-Instruct OpenAI-compatible API

This repository runs the exact `Qwen/Qwen2.5-7B-Instruct` 7.61B parameter model with the official GGUF `Q4_K_M` quantization and the llama.cpp runtime. Model weights are downloaded at runtime and are intentionally not committed to Git.

## API

The FastAPI server exposes:

- `GET /health` — readiness, model load time, runtime, quantization, context, and CPU settings.
- `GET /v1/models` — OpenAI-compatible model list; requires `Authorization: Bearer <API_KEY>` or `X-API-Key`.
- `POST /v1/chat/completions` — OpenAI-compatible chat completions with system prompts, history, temperature, max tokens, and SSE streaming.

The default system prompt understands English and Roman Hindi/Hinglish and tells the model not to pretend it has direct shell, file, network, or MCP access. External tools must be implemented by the calling agent/tool layer.

## Local CPU run

```bash
sudo apt-get install -y build-essential cmake
python3 -m venv .venv && source .venv/bin/activate
CMAKE_ARGS='-DGGML_NATIVE=OFF' pip install -r requirements.txt
# Build llama.cpp's split-file merger, then make it available on PATH.
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build -DGGML_NATIVE=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build /tmp/llama.cpp/build --config Release -j2 --target llama-gguf-split
export PATH="/tmp/llama.cpp/build/bin:$PATH"
bash scripts/download_model.sh
export API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export MODEL_PATH=models/qwen2.5-7b-instruct-q4_k_m.gguf
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

## GitHub Actions

`.github/workflows/qwen-api-test.yml` uses a temporary public Ubuntu runner. It builds the GGUF merge tool, downloads and merges the official Q4_K_M shards, installs the llama.cpp Python binding, loads the real model, starts the API, runs authenticated chat and streaming tests, and uploads benchmark logs. It does **not** create a permanent API host: GitHub-hosted runners are ephemeral and stop after the job.

Set the repository secret `QWEN_API_KEY` if a stable test key is desired; otherwise the workflow generates a job-only random key. Never place a key in source, commits, or logs.

## Limitations

CPU-only 7B inference is resource-intensive. A persistent public endpoint requires a separate free hosting provider with sufficient RAM, storage, and long-running process support; GitHub Actions alone cannot provide that. This repository intentionally does not activate external hosting or paid services.
