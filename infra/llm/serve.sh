#!/usr/bin/env bash
# Local vLLM server for the prompt editor (OpenAI-compatible at http://127.0.0.1:8000/v1).
# Runs from infra/llm/.venv, never the root env. Binds 127.0.0.1 ONLY: dev mode exposes
# /sleep and /wake_up, which the worker uses to free VRAM during heavy GPU stages.
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${LLM_MODEL_PATH:-cyankiwi/Qwen3.5-9B-AWQ-4bit}"

export VLLM_SERVER_DEV_MODE=1
export HF_HUB_OFFLINE=1  # never download at startup; fetch the weights explicitly (see README)

# --served-model-name: clients ask for "scaenographia", so swapping checkpoints needs no client change.
# --limit-mm-per-prompt: Qwen3.5 reads images natively; allow a few reference images per request
#   and no video, so vLLM profiles (and reserves) memory for that and not for its 999 default.
# --mm-processor-kwargs max_pixels: images are resized to at most ~1 MP (~1k tokens). Unbounded,
#   vLLM reserves activations for a 16k-token image and the KV cache no longer fits in 0.35.
# --max-num-seqs 16: one local user. Qwen3.5's linear-attention layers need one state block per
#   running sequence; vLLM's default 256 exceeds the ~126 that fit in the 0.35 budget and it refuses to start.
# Parsers per the Qwen3.5 model card: qwen3_coder (tool calls), qwen3 (reasoning).
exec uv run --frozen vllm serve "$MODEL" \
  --served-model-name scaenographia \
  --host 127.0.0.1 --port 8000 \
  --gpu-memory-utilization 0.35 \
  --max-model-len 16384 \
  --max-num-seqs 16 \
  --enable-sleep-mode \
  --limit-mm-per-prompt '{"image": 4, "video": 0}' \
  --mm-processor-kwargs '{"max_pixels": 1048576}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  "$@"
