# Third-party code and model weights

> **Non-commercial weights are marked ⚠ NON-COMMERCIAL.** This project itself is PolyForm
> Noncommercial (see ../LICENSE.md); anyone re-licensing it for commercial use must swap those
> weights for commercially licensed ones first.

## Code (git submodules)

| Submodule | Used for | Licence | Commercial use | Source |
|---|---|---|---|---|
| `third_party/vggt` @ a288dd0 | reconstruct stage: keyframes -> poses + point cloud | VGGT License v1 (Meta, July 2025) with its Acceptable Use Policy | Allowed, except military applications | https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt |
| `third_party/SpatialLM` @ 8913c44 (installed via `third_party/spatiallm-shim`) | layout stage: point cloud -> walls, doors, windows, boxes | Llama 3.2 Community License (whole repo) | Allowed under its terms: "Built with Llama" attribution, and a separate licence from Meta above 700M monthly active users | https://github.com/manycore-research/SpatialLM/blob/main/LICENSE.txt |

## Model weights

| Weights | Used for | Licence | Source |
|---|---|---|---|
| `cyankiwi/Qwen3.5-9B-AWQ-4bit` (AWQ 4-bit of `Qwen/Qwen3.5-9B`) | Prompt editor tool calling (infra/llm) | Apache-2.0 (inherited from Qwen3.5-9B) | https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit, https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/LICENSE |
| `facebook/VGGT-1B` (default `VGGT_CHECKPOINT`) | reconstruct stage | **⚠ NON-COMMERCIAL: CC-BY-NC-4.0** | https://huggingface.co/facebook/VGGT-1B |
| `facebook/VGGT-1B-Commercial` (not downloaded; gated, request access on Hugging Face) | reconstruct stage, for commercial use: **the only VGGT checkpoint that allows it** | VGGT License v1 + Acceptable Use Policy (commercial use allowed, except military) | https://huggingface.co/facebook/VGGT-1B-Commercial |
| `manycore-research/SpatialLM1.1-Qwen-0.5B` (Qwen2.5-0.5B-Instruct + Sonata point encoder) | layout stage | **⚠ NON-COMMERCIAL: CC-BY-NC-4.0** | https://huggingface.co/manycore-research/SpatialLM1.1-Qwen-0.5B |
| `manycore-research/SpatialLM1.1-Llama-1B` (not downloaded) | commercial alternative for the layout stage | Llama 3.2 Community License (commercial use allowed under its terms) | https://huggingface.co/manycore-research/SpatialLM1.1-Llama-1B |
