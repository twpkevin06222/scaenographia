![scaenographia: a 2D floor plan and a walkthrough video, turned into a 3D home you can furnish by prompt.](docs/figures/scaenographia_banner.png)

Reconstruct a house in 3D from a 2D floor plan image and a first-person walkthrough
video, then add furniture by typing prompts. Everything runs locally on one GPU; no
cloud ML APIs.

The name comes from Vitruvius' three drawings: *ichnographia* (ground plan),
*orthographia* (elevation) and *scaenographia* (perspective view).

## Pipeline

1. Floor plan image → walls, doors and windows → corrected in a 2D editor → scaled → DXF + scene JSON.
2. Walkthrough video → keyframes → camera poses and point cloud.
3. Point cloud → room layout and object boxes.
4. Video reconstruction registered to the floor plan.
5. Scene graph → three.js viewer; optional photoreal view from a Gaussian splat fitted to the keyframes.
6. Prompt → local LLM picks placement tools → solver places furniture in the scene.

## Requirements

- Linux (or WSL2) with an NVIDIA GPU; developed on an RTX 5090 (sm_120)
- NVIDIA driver supporting CUDA 13, and the CUDA 13.x toolkit (`CUDA_HOME` set)
- [uv](https://docs.astral.sh/uv/), Node.js >= 22.18 (`web/.nvmrc`: `nvm use` in `web/`) and pnpm, ffmpeg, cmake, gcc/g++

## Setup

```bash
uv sync --all-groups    # Python 3.12 env in .venv, torch from the CUDA 13.0 index
cd web && pnpm install  # frontend
```

The local LLM for the prompt editor is a separate uv project: see [infra/llm/README.md](infra/llm/README.md).

Model weights are never downloaded during a job. Floor plan vectorization (CubiCasa5k), reconstruction
(VGGT) and layout (SpatialLM) need:

```bash
uv run hf download facebook/VGGT-1B model.safetensors config.json   # ~4.7 GB, non-commercial (CC-BY-NC-4.0)
uv run hf download manycore-research/SpatialLM1.1-Qwen-0.5B                     # ~2.3 GB, non-commercial (CC-BY-NC-4.0)
# CubiCasa5k: ~209 MB from Google Drive, non-commercial (CC-BY-NC-4.0)
mkdir -p checkpoints/cubicasa5k && curl -L -o checkpoints/cubicasa5k/model_best_val_loss_var.pkl \
  "https://drive.usercontent.google.com/download?id=1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK&export=download&confirm=t"
echo "dd20b4e1bf1d670f2125107b079df06958b1ccd36e49a464ab739aeb00b8e7a2  checkpoints/cubicasa5k/model_best_val_loss_var.pkl" | sha256sum -c
```

For commercial use, get access to `facebook/VGGT-1B-Commercial` on Hugging Face, download it the same
way and set `VGGT_CHECKPOINT=facebook/VGGT-1B-Commercial`. See [third_party/LICENSES.md](third_party/LICENSES.md).
Furniture models (`assets/models/*.glb`) are committed. They come from Kenney's Furniture Pack (CC0) and
are rebuilt with `uv run scripts/build_assets.py kenney_furniturePack.zip` (see the script for the URL).

Clone with `git clone --recursive` (or run `git submodule update --init`) to get `third_party/`.

## Run

```bash
docker compose -f infra/docker-compose.yml up -d              # redis
infra/llm/serve.sh                                            # vLLM on 127.0.0.1:8000 (optional: prompts)
uv run rq worker gpu                                          # GPU worker
uv run uvicorn scaenographia.api.main:app --port 8080 --reload  # API (8000 is vLLM's)
cd web && pnpm dev                                            # http://localhost:5173
```

### Scene store

Every save of a scene (editor, prompt, `vectorize_floorplan`, `register`) is kept as a new
version: `GET /projects/<id>/scene/versions` lists them, `.../versions/<n>` returns one.
`scene/scene.json` is still written as an export of the latest version.

By default the versions live in a DuckDB file, `data/scaenographia.duckdb`; nothing to run. To
use PostgreSQL instead, start it and point the API and the worker at it:

```bash
POSTGRES_PASSWORD=... docker compose -f infra/docker-compose.yml --profile postgres up -d postgres
export SCAENOGRAPHIA_DB=postgresql://scaenographia:$POSTGRES_PASSWORD@127.0.0.1:5432/scaenographia
```

A project saved before the store existed is imported from its `scene.json` the first time it
is opened. Switching backends does not copy history across. Postgres tests run when
`SCAENOGRAPHIA_TEST_PG` names a disposable database.

## Quickstart: plan to furnished DXF (phase 1)

```bash
uv sync --all-groups && (cd web && pnpm install)
just llm   # local VLM on 127.0.0.1:8000 (first run: see infra/llm/README.md)
just dev   # redis, API :8080, worker, web http://localhost:5173
```

Then, in the web app:

1. Create a project, upload the floor plan image and click **Run vectorize_floorplan**
   (CubiCasa5k: walls, doors, windows, rooms).
2. Click **Open design editor (variants)**, then **Start from the current plan**: the corrected draft becomes the base scene, and
   your work goes into a variant (an op log you can undo and duplicate).
3. **Calibrate image**: draw over a length you know and type its real length. The image and the
   plan scale together (a `scale_plan` op). Walls that were only rescaled still count as as-built.
4. Draw a **line** across a room and ask *"a partition here with a door in the middle"*. The answer
   is shown as a ghost, so you can check it before you accept it.
5. Attach a product photo, double-click it, and drag a box around the object. SAM 2.1 cuts it
   out, and the VLM reads its category and any printed size. Then click **Find or generate**:
   SigLIP 2 looks for it in the catalogue, and if it isn't there, TRELLIS.2 generates it.
   Draw a box on the plan and ask *"this table here"*.
6. The **Warnings** list beside the plan (blocked doors, overlaps, narrow walkways) updates after every change.
7. Click **Export DXF** (or `GET /projects/<id>/variants/<variant id>/export.dxf`). Walls are on
   separate as-built, proposed and demolished layers. The DXF also has openings, rooms,
   furniture blocks and dimensions, all in metres.

Step 5 needs models that are downloaded only when you ask (licences in
[third_party/LICENSES.md](third_party/LICENSES.md)):

```bash
uv run python -c 'from huggingface_hub import hf_hub_download as d; d("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt", local_dir="checkpoints/sam2")'
uv run python -c 'from huggingface_hub import hf_hub_download as d; [d("timm/ViT-B-16-SigLIP2-256", f, local_dir="checkpoints/siglip2") for f in ("open_clip_config.json", "open_clip_model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")]'
uv run scripts/fetch_catalog.py --list   # CC0 starter furniture: what and how much, then without --list
uv run scripts/fetch_materials.py --list # CC0 PBR materials (~160 MB at 1K), then without --list
# Generation (optional): TRELLIS.2 in its own env; DINOv3 is gated, so accept Meta's terms on Hugging Face first
envs/trellis2/prepare_sources.sh && (cd envs/trellis2 && uv sync)
```

You can also import your own GLB, glTF, OBJ or FBX model in the same viewer. `tests/e2e/test_phase1.py`
runs these steps through the API with the models mocked: `uv run pytest tests/e2e`.

## Status

All pipeline stages run on local models: `vectorize_floorplan` (CubiCasa5k), `extract_frames`
(ffmpeg), `reconstruct` (VGGT), `layout` (SpatialLM) and `register` (chamfer search + ICP), `splat` (gsplat, no pretrained weights; ~1.5 min for 60 keyframes), plus
prompt-driven furnishing through the local LLM. Tested on rendered plans and the VGGT example
videos and one real walkthrough of an empty house.

## License

[PolyForm Noncommercial 1.0.0](LICENSE.md): free for personal, research, educational and other
noncommercial use; commercial use is not permitted. Third-party code and model weights keep their
own licences, some of them also non-commercial: see [third_party/LICENSES.md](third_party/LICENSES.md).
