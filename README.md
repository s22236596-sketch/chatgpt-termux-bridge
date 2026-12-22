# Qwen2.5-7B-Instruct OpenAI-Compatible API

This service runs the exact `Qwen/Qwen2.5-7B-Instruct` 7.61B-parameter model using the official Qwen GGUF `Q4_K_M` quantization and the `llama.cpp` runtime. The official upstream model repository serves two split GGUF files; `scripts/download_model.sh` downloads and merges them at runtime. Model weights are intentionally excluded from Git.

## API

- `GET /health` reports readiness, model load duration, context and CPU settings, system RAM/CPU telemetry, and process RSS. It does not require authentication.
- `GET /v1/models` returns the OpenAI-compatible model list; requires `Authorization: Bearer <API_KEY>` or `X-API-Key`.
- `POST /v1/chat/completions` supports chat history, system messages, temperature, token limits, SSE streaming, JSON-object response format, and OpenAI-compatible function tools/tool choice. Requires an API key.

The default system prompt understands English and Roman Hindi/Hinglish, replies in Hinglish by default, and switches to English when asked. It also instructs the model not to pretend to have direct shell, file, network, or MCP access.

Function calling returns `tool_calls` for the client/agent to inspect. **The API server does not execute tools.** The calling agent must validate and execute approved file/shell/network/MCP operations, then send the tool result back as conversation history. This is an inference endpoint, not a complete MCP agent runtime.

Example request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-7B-Instruct","messages":[{"role":"user","content":"Bhai mujhe Python coding sikhao."}],"temperature":0.3,"max_tokens":128}'
```

## Local CPU run

Requirements: a supported C/C++ toolchain, CMake, Python, sufficient RAM for the 4.68 GB quantized weights plus runtime/context memory, and several gigabytes of free disk.

```bash
sudo apt-get install -y build-essential cmake python3-dev
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
# Build llama.cpp's split-file merger.
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build -DGGML_NATIVE=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build /tmp/llama.cpp/build --config Release -j2 --target llama-gguf-split
export PATH="/tmp/llama.cpp/build/bin:$PATH"
bash scripts/download_model.sh
export API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export MODEL_PATH=models/qwen2.5-7b-instruct-q4_k_m.gguf
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

For a real reachable endpoint, protect it with TLS/reverse-proxy configuration and store `API_KEY` only in the hosting platform's secret manager. Never commit secrets or model weights.

## GitHub Actions test

`.github/workflows/qwen-api-test.yml` uses a temporary public Ubuntu runner. It builds the GGUF merge tool, downloads and merges the official Q4_K_M shards, installs `llama.cpp`'s Python binding, loads the real model, starts the API, tests authenticated chat and streaming, runs the five requested Hinglish prompts plus JSON and function-calling probes, and uploads benchmark output. It does **not** create a permanent API host: GitHub-hosted runners are temporary and stop after the job.

Set the repository secret `QWEN_API_KEY` if a stable test key is desired; otherwise the workflow generates a job-only random key. The test key is never written to source or benchmark output.

## Hosting limitations

CPU-only 7B inference is resource-intensive. GitHub Actions is for temporary validation, not serving a persistent API.

The best verified no-subscription candidate is an [Oracle Cloud Always Free Ampere A1 VM](https://docs.oracle.com/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm): Oracle currently documents a shared monthly allowance equivalent to 2 OCPUs, 12 GB RAM, and 200 GB block storage (a minimum 47 GB boot volume), available for the life of the account. This should fit the Q4_K_M model with a modest 4096-token context, but has limited CPU throughput, regional capacity may be unavailable, and Oracle may reclaim idle instances if CPU, network, and (A1 only) memory utilization all remain below its thresholds for seven days. Oracle account creation requires payment-card identity verification, even though Always Free usage itself is not charged; it may place a temporary verification hold. No account has been created or VM provisioned here.

Two alternatives are not viable for this no-paid-plan requirement at the time checked: [Hugging Face Spaces](https://huggingface.co/docs/hub/en/spaces-overview) lists 2 vCPU/16 GB/50 GB CPU Basic hardware but currently says Gradio/Docker compute Spaces require a Pro/Team/Enterprise plan and free hardware sleeps; [Render free web services](https://render.com/docs/free) sleep after 15 minutes, lose local files on restart, and have only 750 free instance-hours per workspace per month. Do not use artificial keep-alives to evade hosting limits. A persistent endpoint therefore still requires the user's authorization and account setup on Oracle, or another explicitly approved host.
