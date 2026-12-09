# Third-party code and model weights

> **Non-commercial weights are marked ⚠ NON-COMMERCIAL.** This project itself is PolyForm
> Noncommercial (see ../LICENSE.md); anyone re-licensing it for commercial use must swap those
> weights for commercially licensed ones first.

## Code (git submodules)

| Submodule | Used for | Licence | Commercial use | Source |
|---|---|---|---|---|
| `third_party/vggt` @ a288dd0 | reconstruct stage: keyframes -> poses + point cloud | VGGT License v1 (Meta, July 2025) with its Acceptable Use Policy | Allowed, except military applications | https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt |
| `third_party/MASt3R-SLAM` @ e6f4e3d (installed via `third_party/mast3r-slam-shim`; CUDA kernels built for sm_120 by `third_party/mast3r-slam-kernels`) | reconstruct stage, `method=mast3r_slam`: long walkthroughs -> keyframe poses + point cloud | **⚠ NON-COMMERCIAL: CC BY-NC-SA 4.0**. Its vendored `thirdparty/mast3r` (MASt3R, DUSt3R, CroCo, Naver) is also CC BY-NC-SA 4.0; `gn_kernels.cu` includes DROID-SLAM code (BSD-3-Clause); `thirdparty/mast3r/asmk` is MIT; `thirdparty/eigen` (nested submodule) is MPL-2.0 | No | https://github.com/rmurai0610/MASt3R-SLAM/blob/main/LICENSE.md, https://github.com/naver/mast3r/blob/main/LICENSE |
| `third_party/SpatialLM` @ 8913c44 (installed via `third_party/spatiallm-shim`) | layout stage: point cloud -> walls, doors, windows, boxes | Llama 3.2 Community License (whole repo) | Allowed under its terms: "Built with Llama" attribution, and a separate licence from Meta above 700M monthly active users | https://github.com/manycore-research/SpatialLM/blob/main/LICENSE.txt |
| `third_party/TRELLIS.2` @ 75fbf01 (shallow; run from `envs/trellis2`) | make_object stage: reference cutout -> textured 3D model | MIT | Allowed | https://github.com/microsoft/TRELLIS.2/blob/main/LICENSE |
| `third_party/CubiCasa5k` @ c344402 (installed via `third_party/cubicasa5k-shim`) | vectorize_floorplan stage: plan image -> walls, openings, rooms | **⚠ NON-COMMERCIAL: CC-BY-NC-4.0** (code, model and dataset) | No | https://github.com/CubiCasa/CubiCasa5k/blob/master/LICENSE |

## Libraries with their own role in a stage

| Package | Used for | Licence | Commercial use | Source |
|---|---|---|---|---|
| `lietorch` @ e7df865 (git, `recon` group; CUDA kernels built for sm_120) | MASt3R-SLAM's Sim(3) and SE(3) poses | BSD-3-Clause | Allowed | https://github.com/princeton-vl/lietorch |
| `usd-core` 26.11 (PyPI, `recon` group) | calibrate stage: reads Apple RoomPlan USDZ scans | Tomorrow Open Source Technology License 1.0 (Pixar; Apache-2.0 based) | Allowed | https://github.com/PixarAnimationStudios/OpenUSD/blob/release/LICENSE.txt |
| `faiss-cpu`, `roma` (PyPI, `recon` group) | MASt3R-SLAM: retrieval index (loop closure), rotations | MIT (faiss), BSD-3-Clause (roma) | Allowed | https://github.com/facebookresearch/faiss, https://github.com/naver/roma |
| `gsplat` 1.5.3 (PyPI, `splat` group; CUDA kernels JIT-built) | splat stage: fits a Gaussian splat to the keyframes, no pretrained weights | Apache-2.0 | Allowed | https://github.com/nerfstudio-project/gsplat |
| `sam2` 1.1.0 (PyPI, `objects` group) | segment_reference stage: cuts an object out of a reference image | Apache-2.0 (code); BSD-3-Clause parts | Allowed | https://github.com/facebookresearch/sam2 |
| `open-clip-torch` (PyPI, `retrieval` group) | make_object stage: loads SigLIP 2 | MIT | Allowed | https://github.com/mlfoundations/open_clip |
| `fast-simplification` (PyPI, `objects` group) | normalize: decimation to the triangle budget | MIT | Allowed | https://github.com/pyvista/fast-simplification |
| CuMesh @ 12289e1, FlexGEMM @ 6dd94a8, o-voxel (TRELLIS.2) (built in `envs/trellis2` for sm_120) | TRELLIS.2's mesh, sparse-conv and voxel kernels | MIT | Allowed | https://github.com/JeffreyXiang/CuMesh, https://github.com/JeffreyXiang/FlexGEMM |
| nvdiffrast v0.4.0 @ 253ac4f (built in `envs/trellis2`) | TRELLIS.2's GLB export (`o_voxel.postprocess.to_glb` bakes textures by rasterizing UVs with it) | **⚠ NON-COMMERCIAL: NVIDIA Source Code License (1-Way Commercial)**: research or evaluation only, except by NVIDIA. Generated objects depend on it until the texture bake is replaced | No | https://github.com/NVlabs/nvdiffrast/blob/main/LICENSE.txt |
| `xformers` 0.0.36 + `mslk` (cu130 index) (in `envs/trellis2`) | TRELLIS.2 sparse attention | BSD-3-Clause | Allowed | https://github.com/facebookresearch/xformers |
| `cairosvg` 2.9.1 + `cairocffi` (PyPI, core; needs system libcairo) | space plan: SVG sheets -> PDF | LGPL-3.0-or-later (cairosvg), BSD-3-Clause (cairocffi), LGPL-2.1/MPL-1.1 (cairo); used unmodified as a dynamically imported library | Allowed | https://github.com/Kozea/CairoSVG |
| `diffusers` 0.43.0 + `transformers` 5.27.0 + `accelerate` (PyPI, in `envs/render`) | render_concept stage: the diffusion pipelines | Apache-2.0 | Allowed | https://github.com/huggingface/diffusers |
| `@sparkjsdev/spark` 2.4.0 (npm) | Photoreal view: renders the splat in three.js | MIT | Allowed | https://github.com/sparkjsdev/spark |

## Model weights

| Weights | Used for | Licence | Source |
|---|---|---|---|
| `cyankiwi/Qwen3.5-9B-AWQ-4bit` (AWQ 4-bit of `Qwen/Qwen3.5-9B`) | Prompt editor tool calling (infra/llm) | Apache-2.0 (inherited from Qwen3.5-9B) | https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit, https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/LICENSE |
| `facebook/VGGT-1B` (default `VGGT_CHECKPOINT`) | reconstruct stage | **⚠ NON-COMMERCIAL: CC-BY-NC-4.0** | https://huggingface.co/facebook/VGGT-1B |
| `facebook/VGGT-1B-Commercial` (not downloaded; gated, request access on Hugging Face) | reconstruct stage, for commercial use: **the only VGGT checkpoint that allows it** | VGGT License v1 + Acceptable Use Policy (commercial use allowed, except military) | https://huggingface.co/facebook/VGGT-1B-Commercial |
| Naver MASt3R: `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric` (Hugging Face, Naver's own repo: the same weights as their `.pth`) and `..._retrieval_trainingfree.pth` + `..._retrieval_codebook.pkl` (download.europe.naverlabs.com), all in `checkpoints/mast3r/` (`MAST3R_CHECKPOINTS`) | reconstruct stage, `method=mast3r_slam`: matching and loop-closure retrieval. No commercially licensed MASt3R checkpoint exists; long walkthroughs fall back to VGGT in chunks for commercial use | **⚠ NON-COMMERCIAL: CC BY-NC-SA 4.0**, and the terms of its training datasets, several of them non-commercial (`third_party/MASt3R-SLAM/thirdparty/mast3r/CHECKPOINTS_NOTICE`) | https://github.com/naver/mast3r#checkpoints |
| `manycore-research/SpatialLM1.1-Qwen-0.5B` (Qwen2.5-0.5B-Instruct + Sonata point encoder) | layout stage | **⚠ NON-COMMERCIAL: CC-BY-NC-4.0** | https://huggingface.co/manycore-research/SpatialLM1.1-Qwen-0.5B |
| `manycore-research/SpatialLM1.1-Llama-1B` (not downloaded) | commercial alternative for the layout stage | Llama 3.2 Community License (commercial use allowed under its terms) | https://huggingface.co/manycore-research/SpatialLM1.1-Llama-1B |
| `facebook/sam2.1-hiera-large` (`checkpoints/sam2/sam2.1_hiera_large.pt`) | segment_reference stage | Apache-2.0 | https://huggingface.co/facebook/sam2.1-hiera-large |
| `timm/ViT-B-16-SigLIP2-256` (open_clip copy of `google/siglip2-base-patch16-256`, same weights) | make_object stage: catalogue retrieval | Apache-2.0 | https://huggingface.co/timm/ViT-B-16-SigLIP2-256, https://huggingface.co/google/siglip2-base-patch16-256 |
| `microsoft/TRELLIS.2-4B` (+ `microsoft/TRELLIS-image-large` `ckpts/ss_dec_conv3d_16l8_fp16`), in `checkpoints/hf` | make_object stage: image -> 3D | MIT | https://huggingface.co/microsoft/TRELLIS.2-4B |
| `facebook/dinov3-vitl16-pretrain-lvd1689m` (gated: accept its terms on Hugging Face) | TRELLIS.2's image encoder | DINOv3 License (Meta): commercial use allowed under its terms and Acceptable Use Policy | https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m |
| `briaai/RMBG-2.0` (**not used, not downloaded**: TRELLIS.2's background remover is stubbed out; inputs are SAM cutouts) | — | **⚠ NON-COMMERCIAL: CC-BY-NC-4.0** | https://huggingface.co/briaai/RMBG-2.0 |
| CubiCasa5k `model_best_val_loss_var.pkl` (the only published checkpoint; Google Drive, sha256 `dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2`) | vectorize_floorplan stage | **⚠ NON-COMMERCIAL: CC-BY-NC-4.0** | https://drive.google.com/file/d/1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK |
| `Qwen/Qwen-Image-Edit-2511` (not downloaded yet) | render_concept `qwen_edit`: multi-image edit of the 3D view (envs/render) | Apache-2.0 | https://huggingface.co/Qwen/Qwen-Image-Edit-2511 |
| `Qwen/Qwen-Image` (downloaded to `checkpoints/hf`, revision `75e0b4be`) | render_concept `qwen_controlnet`: base model | Apache-2.0 | https://huggingface.co/Qwen/Qwen-Image |
| `InstantX/Qwen-Image-ControlNet-Union` (downloaded to `checkpoints/hf`, revision `b13036f0`) | render_concept `qwen_controlnet`: depth + canny control | Apache-2.0 | https://huggingface.co/InstantX/Qwen-Image-ControlNet-Union |
| `black-forest-labs/FLUX.2-klein-4B` (downloaded to `checkpoints/hf`, revision `e7b7dc27`) | render_concept `flux2_klein4b`: fast previews. **Never the [klein] 9B or FLUX.2 [dev]: both non-commercial** | Apache-2.0 | https://huggingface.co/black-forest-labs/FLUX.2-klein-4B |

## 3D assets

| Assets | Used for | Licence | Source |
|---|---|---|---|
| Kenney Furniture Pack 1.0 (15 models -> `assets/models/*.glb` via `scripts/build_assets.py`; zip sha256 `68afa4e6dc8a53942379fb47f1e84ec735d46b77bb1c1ceb968e245693dde067`) | Furniture in the 3D viewer, one model per catalogue category | CC0 1.0 (public domain; credit "Kenney" welcome, not required). Licence text in `assets/models/LICENSE-Kenney.txt` | https://kenney.nl/assets/furniture-kit, mirrored at https://opengameart.org/content/furniture-kit |
| Poly Haven furniture, 47 models at 2k (`scripts/fetch_catalog.py` -> `assets/local/ph-*`, gitignored) | Starter catalogue: living, bedroom, dining, study | CC0 1.0 | https://polyhaven.com/models/furniture, https://polyhaven.com/license |
| Kenney Furniture Pack 1.0: toilet, bathroomSink, bathtub, shower (`scripts/fetch_catalog.py` -> `assets/local/kenney-*`) | Starter catalogue: bathroom | CC0 1.0 | https://opengameart.org/content/furniture-kit |
| ambientCG, 26 PBR materials at 1K (`scripts/fetch_materials.py` -> `assets/materials/acg-*`, gitignored) | Surface materials: woods, tiles, marble, travertine, concrete, plaster, carpet, fabric, leather, metals | CC0 1.0 | https://ambientcg.com, https://docs.ambientcg.com/license/ |
| Poly Haven, 14 PBR textures at 1K (`scripts/fetch_materials.py` -> `assets/materials/ph-*`, gitignored), plus 8 plaster colours tinted locally from `white_plaster_02` (`assets/materials/plaster-*`) | Surface materials: woods, marble, plaster, tiles, concrete, leather, denim | CC0 1.0 | https://polyhaven.com/textures, https://polyhaven.com/license |
| Curated plain-colour materials and styles (`assets/materials.json`, `assets/styles.json`) | Default materials and the Plain, Japandi and Industrial styles | Written for this project (no third-party content) | - |
| Objects generated with TRELLIS.2 or imported (`assets/local/ref-*`, `imp-*`) | Catalogue entries made on this machine | Generated: as your reference image allows. Imported: the model's own licence, recorded in its catalogue entry | — |
