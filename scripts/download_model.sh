#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR="${MODEL_DIR:-models}"
MODEL_REVISION="${MODEL_REVISION:-bb5d59e06d9551d752d08b292a50eb208b07ab1f}"
mkdir -p "$MODEL_DIR"
MERGED="$MODEL_DIR/qwen2.5-7b-instruct-q4_k_m.gguf"
if [[ -f "$MERGED" ]]; then
  ls -lh "$MERGED"
  exit 0
fi
python -m huggingface_hub.commands.huggingface_cli download \
  Qwen/Qwen2.5-7B-Instruct-GGUF \
  --revision "$MODEL_REVISION" \
  --include 'qwen2.5-7b-instruct-q4_k_m*.gguf' \
  --local-dir "$MODEL_DIR" \
  --local-dir-use-symlinks False
FIRST="$MODEL_DIR/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
if [[ -f "$FIRST" && ! -f "$MERGED" ]]; then
  if command -v llama-gguf-split >/dev/null 2>&1; then
    llama-gguf-split --merge "$FIRST" "$MERGED"
  else
    echo 'llama-gguf-split is required to merge official split GGUF files' >&2
    exit 1
  fi
fi
[[ -f "$MERGED" ]] || { echo "Merged model not found: $MERGED" >&2; exit 1; }
rm -f "$MODEL_DIR"/qwen2.5-7b-instruct-q4_k_m-0000*-of-00002.gguf
ls -lh "$MERGED"
