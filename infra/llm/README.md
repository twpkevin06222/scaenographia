# Local LLM server (vLLM)

The prompt editor turns text into placement tool calls with a local model served by vLLM.
No hosted LLM APIs are used. This directory is its **own uv project** with its own `.venv`:
vLLM pins its own torch, so it must never be installed into the repo's root `.venv`.

## Install

```bash
cd infra/llm
uv sync          # vLLM 0.34.0 + torch 2.14.0+cu130 into infra/llm/.venv
uv run python -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.cuda.get_device_name(0))"
```

`pyproject.toml` pins vLLM and points torch, torchvision and torchaudio at the PyTorch cu130
index, which is the project equivalent of `uv pip install vllm --torch-backend=cu130`.

## Model

[`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit): an AWQ 4-bit
quantization of [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0), about 9.1 GB.
Qwen3.5-9B is the newest Qwen instruct model between 8 and 14B. The FP8 build
(`RedHatAI/Qwen3.5-9B-FP8-dynamic`, 14 GB) does not fit in the 0.35 x 32 GB budget.

Download it (about 9.1 GB) into the Hugging Face cache:

```bash
cd infra/llm
uv run hf download cyankiwi/Qwen3.5-9B-AWQ-4bit
```

`serve.sh` runs with `HF_HUB_OFFLINE=1`, so it never downloads anything itself.

## Run

```bash
infra/llm/serve.sh                     # http://127.0.0.1:8000/v1, model name "scaenographia"
LLM_MODEL_PATH=/path/to/other/checkpoint infra/llm/serve.sh   # try another checkpoint
```

- `--gpu-memory-utilization 0.35` caps vLLM at about 11 GB, leaving the rest for the GPU stages.
  Measured on the RTX 5090: **11,140 MiB** in total (7.49 GiB weights, 3.11 GiB KV cache = 58,637
  tokens or 3.6 full 16k requests, 0.14 GiB CUDA graphs). Asleep (level 1) it holds 980 MiB;
  sleeping takes about 2.4 s and wake-up restores the full 11,140 MiB.
- `--max-num-seqs 16`: Qwen3.5's linear-attention layers need one state block per running
  sequence, and vLLM's default of 256 does not fit the budget (it refuses to start).
- `--enable-sleep-mode` plus `VLLM_SERVER_DEV_MODE=1` expose `POST /sleep?level=1` and
  `POST /wake_up`. The worker calls them around heavy stages (reconstruct, layout). These
  endpoints have no auth, so the server binds **127.0.0.1 only**. Never change it to 0.0.0.0.
- `--tool-call-parser qwen3_coder` and `--reasoning-parser qwen3` follow the Qwen3.5 model card.
  The client sends `tool_choice="required"`, so vLLM constrains decoding to the tool schemas,
  and it disables thinking (`enable_thinking: false`) for fast, direct tool calls.

The app reads `LLM_BASE_URL` (default `http://127.0.0.1:8000/v1`) and `LLM_MODEL`
(default `scaenographia`). The scaenographia API therefore runs on port **8080**.
