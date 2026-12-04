# Third-party code and model weights

> **Non-commercial weights are marked ⚠ NON-COMMERCIAL.** This project itself is PolyForm
> Noncommercial (see ../LICENSE.md); anyone re-licensing it for commercial use must swap those
> weights for commercially licensed ones first.

## Code (git submodules)

| Submodule | Used for | Licence | Commercial use | Source |
|---|---|---|---|---|
| `third_party/vggt` @ a288dd0 | reconstruct stage: keyframes -> poses + point cloud | VGGT License v1 (Meta, July 2025) with its Acceptable Use Policy | Allowed, except military applications | https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt |
| `third_party/SpatialLM` @ 8913c44 (installed via `third_party/spatiallm-shim`) | layout stage: point cloud -> walls, doors, windows, boxes | Llama 3.2 Community License (whole repo) | Allowed under its terms: "Built with Llama" attribution, and a separate licence from Meta above 700M monthly active users | https://github.com/manycore-research/SpatialLM/blob/main/LICENSE.txt |
| `third_party/CubiCasa5k` @ c344402 (installed via `third_party/cubicasa5k-shim`) | vectorize_floorplan stage: plan image -> walls, openings, rooms | **⚠ NON-COMMERCIAL: CC-BY-NC-4.0** (code, model and dataset) | No | https://github.com/CubiCasa/CubiCasa5k/blob/master/LICENSE |

## Libraries with their own role in a stage

| Package | Used for | Licence | Commercial use | Source |
|---|---|---|---|---|
| `gsplat` 1.5.3 (PyPI, `splat` group; CUDA kernels JIT-built) | splat stage: fits a Gaussian splat to the keyframes, no pretrained weights | Apache-2.0 | Allowed | https://github.com/nerfstudio-project/gsplat |
| `@sparkjsdev/spark` 2.4.0 (npm) | Photoreal view: renders the splat in three.js | MIT | Allowed | https://github.com/sparkjsdev/spark |

## Model weights

| Weights | Used for | Licence | Source |
|---|---|---|---|
| `cyankiwi/Qwen3.5-9B-AWQ-4bit` (AWQ 4-bit of `Qwen/Qwen3.5-9B`) | Prompt editor tool calling (infra/llm) | Apache-2.0 (inherited from Qwen3.5-9B) | https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit, https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/LICENSE |
| `facebook/VGGT-1B` (default `VGGT_CHECKPOINT`) | reconstruct stage | **⚠ NON-COMMERCIAL: CC-BY-NC-4.0** | https://huggingface.co/facebook/VGGT-1B |
| `facebook/VGGT-1B-Commercial` (not downloaded; gated, request access on Hugging Face) | reconstruct stage, for commercial use: **the only VGGT checkpoint that allows it** | VGGT License v1 + Acceptable Use Policy (commercial use allowed, except military) | https://huggingface.co/facebook/VGGT-1B-Commercial |
| `manycore-research/SpatialLM1.1-Qwen-0.5B` (Qwen2.5-0.5B-Instruct + Sonata point encoder) | layout stage | **⚠ NON-COMMERCIAL: CC-BY-NC-4.0** | https://huggingface.co/manycore-research/SpatialLM1.1-Qwen-0.5B |
| `manycore-research/SpatialLM1.1-Llama-1B` (not downloaded) | commercial alternative for the layout stage | Llama 3.2 Community License (commercial use allowed under its terms) | https://huggingface.co/manycore-research/SpatialLM1.1-Llama-1B |
| CubiCasa5k `model_best_val_loss_var.pkl` (the only published checkpoint; Google Drive, sha256 `dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2`) | vectorize_floorplan stage | **⚠ NON-COMMERCIAL: CC-BY-NC-4.0** | https://drive.google.com/file/d/1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK |

## 3D assets

| Assets | Used for | Licence | Source |
|---|---|---|---|
| Kenney Furniture Pack 1.0 (15 models -> `assets/models/*.glb` via `scripts/build_assets.py`; zip sha256 `68afa4e6dc8a53942379fb47f1e84ec735d46b77bb1c1ceb968e245693dde067`) | Furniture in the 3D viewer, one model per catalogue category | CC0 1.0 (public domain; credit "Kenney" welcome, not required). Licence text in `assets/models/LICENSE-Kenney.txt` | https://kenney.nl/assets/furniture-kit, mirrored at https://opengameart.org/content/furniture-kit |
