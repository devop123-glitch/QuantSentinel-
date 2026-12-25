from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.container import build_test_container
from backend.api.main import create_app
from backend.api.routes.health import ComponentStatus, database_status
from backend.core.db import ping_database
from backend.engine import ENGINE_VERSION
from tests.agents.helpers import MOMENTUM_SPEC, scripted_llm


@pytest.fixture
def app() -> FastAPI:
    return create_app(build_test_container(scripted_llm(lambda _prompt: MOMENTUM_SPEC)))


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c


def _db(app: FastAPI, status: ComponentStatus) -> None:
    async def fake() -> ComponentStatus:
        return status

    app.dependency_overrides[database_status] = fake


def test_health_ok_when_database_up(app: FastAPI, client: TestClient) -> None:
    _db(app, "ok")
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["engine_version"] == ENGINE_VERSION


def test_health_degraded_not_5xx_when_database_down(app: FastAPI, client: TestClient) -> None:
    _db(app, "unavailable")
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "degraded"


def test_health_needs_no_api_key(client: TestClient) -> None:
    assert client.get("/health").status_code == 200


@pytest.mark.integration
def test_health_against_real_database(client: TestClient) -> None:
    if not ping_database():
        pytest.skip("Postgres not reachable (start it with `docker compose up -d postgres`)")
    assert client.get("/health").json()["database"] == "ok"
