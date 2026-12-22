#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR="${MODEL_DIR:-models}"
mkdir -p "$MODEL_DIR"
python -m huggingface_hub.commands.huggingface_cli download \
  Qwen/Qwen2.5-7B-Instruct-GGUF \
  --include 'qwen2.5-7b-instruct-q4_k_m*.gguf' \
  --local-dir "$MODEL_DIR" \
  --local-dir-use-symlinks False
FIRST="$MODEL_DIR/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
MERGED="$MODEL_DIR/qwen2.5-7b-instruct-q4_k_m.gguf"
if [[ -f "$FIRST" && ! -f "$MERGED" ]]; then
  if command -v llama-gguf-split >/dev/null 2>&1; then
    llama-gguf-split --merge "$FIRST" "$MERGED"
  else
    echo 'llama-gguf-split is required to merge official split GGUF files' >&2
    exit 1
  fi
fi
[[ -f "$MERGED" ]] || { echo "Merged model not found: $MERGED" >&2; exit 1; }
ls -lh "$MERGED"
