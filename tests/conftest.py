import os

import pytest


@pytest.fixture(autouse=True)
def _local_scene_store(monkeypatch):
    """Tests use a DuckDB file under their own SCAENOGRAPHIA_DATA, never a configured database."""
    monkeypatch.delenv("SCAENOGRAPHIA_DB", raising=False)


@pytest.fixture(params=["duckdb", "postgres"])
def backend(request, monkeypatch, tmp_path):
    """Run a test on both scene store backends. Postgres needs SCAENOGRAPHIA_TEST_PG, a URL of a
    disposable database (see infra/docker-compose.yml)."""
    monkeypatch.setenv("SCAENOGRAPHIA_DATA", str(tmp_path))
    if request.param == "postgres":
        url = os.environ.get("SCAENOGRAPHIA_TEST_PG")
        if not url:
            pytest.skip("set SCAENOGRAPHIA_TEST_PG to test the Postgres backend")
        monkeypatch.setenv("SCAENOGRAPHIA_DB", url)
    return request.param
