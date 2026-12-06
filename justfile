# Dev commands. `just` lists them.
compose := "docker compose -f infra/docker-compose.yml"

default:
    @just --list

# redis, then api (:8080) + worker + web (:5173) in one terminal
dev:
    {{compose}} up -d redis
    uv run honcho start -f Procfile

# local vLLM server on 127.0.0.1:8000 (its own env in infra/llm/)
llm *args:
    infra/llm/serve.sh {{args}}

test:
    uv run pytest
    cd web && pnpm test

lint:
    uv run ruff check src tests scripts
    uv run ruff format --check src tests scripts
    cd web && pnpm typecheck && pnpm lint && pnpm format:check

check-gpu:
    uv run python scripts/check_gpu.py

# web/src/types/api.ts from the API's OpenAPI schema (no running server needed)
gen-api:
    uv run python -c 'import json; from scaenographia.api.main import app; print(json.dumps(app.openapi(), indent=1))' > web/src/types/openapi.json
    cd web && pnpm gen:api

# web types from the scene schema, and the resolved fixture the web tests parse
gen-fixtures:
    uv run python -m scaenographia.scene.export_schema
    uv run python -c 'from pathlib import Path; from scaenographia.scene import Scene; from scaenographia.design.variants import resolve; f = Path("tests/fixtures/simple_apartment.json"); f.with_name("simple_apartment.resolved.json").write_text(resolve(Scene.model_validate_json(f.read_text()), []).model_dump_json(indent=1) + "\n")'
