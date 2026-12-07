![scaenographia: a 2D floor plan and a walkthrough video, turned into a 3D home you can furnish by prompt.](docs/figures/scaenographia_banner.png)

Interior-design concepts for a new, empty house, on one local GPU. Upload the floor plan, design
on it in 2D by drawing regions and typing prompts ("a kitchen run along this wall", "a reading
corner like this photo"), and see the same scene in 3D. No cloud ML APIs: prompts and images go to
a local vision-language model.

The name comes from Vitruvius' three drawings: *ichnographia* (ground plan),
*orthographia* (elevation) and *scaenographia* (perspective view).

## How it works

1. **Plan in:** floor plan image → walls, doors, windows and rooms (CubiCasa5k) → corrected and
   scaled in the 2D editor.
2. **Design in 2D:** draw a box, lasso or line on the plan and type what you want there. The local
   VLM picks a tool and its parameters; deterministic resolvers decide positions, materials and
   assets. Ambiguous requests return candidates, shown as ghosts until you accept one.
3. **Reference image → object:** SAM 2.1 cuts the object out of a photo, the VLM reads its
   category and size, SigLIP 2 finds it in the catalogue, or TRELLIS.2 generates it.
4. **3D view of the same scene:** click a surface or an object and prompt its colour, material,
   style or lighting. Changes show in 2D at once.
5. **Out:** DXF with as-built, proposed and demolished layers. Space-plan PDF/SVG, renders and glTF
   export are not built yet.
6. **Later (phase 4):** a walkthrough video is reconstructed (VGGT, SpatialLM), registered to the
   plan and used to check its dimensions. These stages exist from the first version of the project.

### Design model

- One scene graph, two views: 2D and 3D both render the same resolved scene.
- The base scene is the as-built plan. Every change is a typed op in a variant's op log, and the
  scene you see is the base with the ops replayed. This gives undo, side-by-side variants and an
  audit trail.
- Room polygons are derived from the walls. Wall outlines, joins, openings and meshes are built
  once in Python and sent to every client.
- Objects, built-ins and lights are anchored to a wall or to their room, so they follow edits.
- Validation runs after every op and gives located warnings: blocked door swings, narrow walkways,
  overlaps, objects outside rooms, blocked windows and structural wall edits.
- Styles resolve per surface role (floor, walls, wet_wall, builtin_front, ...) in this order:
  surface override, room style, house style, default.

### Region prompt tools

| Tool | Does |
|---|---|
| `place_object_in_region` | One piece of furniture or decor in the region |
| `add_partition`, `remove_walls_in_region`, `add_opening` | Walls and openings |
| `set_room_type` | Room type of the room the region is in |
| `furnish_zone` | Several pieces arranged together (seating area, dining set, bedroom), from a room program |
| `generate_builtin` | Fitted run along a wall: kitchen, wardrobe, vanity, shelving, TV unit, window seat |
| `set_material`, `apply_style`, `swap_object_design` | Colours, materials, styles, furniture design |
| `place_light_grid`, `place_lights_over`, `place_light_strip`, `place_light` | Lighting |

### Room programs and built-ins

- `programs/<room_type>.yaml` (living, dining, kitchen, bedroom, study) lists each room type's
  items, how they relate (against_wall, facing, centred_on, beside, near), their clearances and
  their zones.
- Every clearance names its source (ADA, Neufert, Panero & Zelnik, NKBA, DIN 18011, SMPTE).
  Edit the values there; no code change is needed.
- `fixtures/solver.py` places a zone inside the drawn region:
  - It is deterministic, with a fixed seed.
  - Hard constraints: no overlaps, clearances, door swings.
  - Soft constraints: relations, and a walkable path from the door.
  - It returns ops and the soft constraints it gave up, or an error that says why.
- Built-in module kinds and standard widths are in `src/scaenographia/fixtures/constants.py`.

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

Phase 1 runs end to end: plan → vectorize → correct → variants → region prompts →
reference image → object → warnings → DXF. Built on top of it so far:
- the 3D view
- materials and styles
- lights with a daylight path and presets (morning, midday, golden hour, evening)
- parametric built-ins
- zone furnishing

Not built yet:
- the space-plan PDF/SVG
- diffusion renders
- glTF export
- the client review bundle
- phase 4 calibration on the new design model

The video stages (`extract_frames`, `reconstruct` (VGGT), `layout` (SpatialLM), `register`, `splat`
(gsplat)) run on local models. They have been tested on one real walkthrough of an empty house.

Tests: `just test` (pytest and vitest), `just lint`.

## License

[PolyForm Noncommercial 1.0.0](LICENSE.md): free for personal, research, educational and other
noncommercial use; commercial use is not permitted. Third-party code and model weights keep their
own licences, some of them also non-commercial: see [third_party/LICENSES.md](third_party/LICENSES.md).
