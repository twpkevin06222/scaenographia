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
