# Local LLM server (vLLM)

The prompt editor turns text and reference images into constrained tool calls and JSON with a
local vision-language model served by vLLM (client: `src/scaenographia/prompting/client.py`).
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
Qwen3.5-9B is the newest small Qwen model (checked December 2026: the next family, Qwen3.8,
starts at 27B). It is natively vision-language (no separate -VL build) and calls tools, so it
covers both the text prompts and reference images. There is no 7-8B Qwen3.5; the nearest
alternative, `Qwen/Qwen3-VL-8B-Instruct-FP8`, is a generation older and its ~10.6 GB of FP8
weights leave no KV cache in the 0.35 x 32 GB budget, as does the FP8 Qwen3.5-9B
(`RedHatAI/Qwen3.5-9B-FP8-dynamic`, 14 GB).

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
  Measured on the RTX 5090 with vLLM 0.34.0 and vision enabled: **11,158 MiB** in total (8.35 GiB
  weights including the vision tower, 2.22 GiB KV cache = 37,079 tokens or 2.26 full 16k
  requests). Asleep (level 1) it holds 978 MiB; sleeping takes about 3 s, wake-up 0.25 s and
  restores the full 11,158 MiB. A plan image + JSON extraction took 1.1 s, a two-call tool
  request 0.6 s.
- `--limit-mm-per-prompt '{"image": 4, "video": 0}'` and `--mm-processor-kwargs
  '{"max_pixels": 1048576}'`: up to 4 images per request, each resized to at most ~1 MP. The
  model card gives no image limit; without these vLLM reserves activations for a 16k-token
  image and only 0.67 GiB is left for KV cache, too little for one 16k request (it refuses to
  start). Clients send images as base64 data URLs.
- `--max-num-seqs 16`: Qwen3.5's linear-attention layers need one state block per running
  sequence, and vLLM's default of 256 does not fit the budget (it refuses to start).
- `--enable-sleep-mode` plus `VLLM_SERVER_DEV_MODE=1` expose `POST /sleep?level=1` and
  `POST /wake_up`. The worker calls them around heavy stages (reconstruct, layout). These
  endpoints have no auth, so the server binds **127.0.0.1 only**. Never change it to 0.0.0.0.
- `--enable-auto-tool-choice --tool-call-parser qwen3_coder` and `--reasoning-parser qwen3`
  follow the Qwen3.5 model card and the vLLM recipe. The client sends OpenAI strict schemas with
  `tool_choice="required"` (tool calls) or `response_format` `json_schema` (extraction), so vLLM
  constrains decoding to them, and it disables thinking (`enable_thinking: false`) for fast,
  direct answers.

The app reads `LLM_BASE_URL` (default `http://127.0.0.1:8000/v1`) and `LLM_MODEL`
(default `scaenographia`). The scaenographia API therefore runs on port **8080**.
