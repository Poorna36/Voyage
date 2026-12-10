"""
tests/test_observability.py
===========================
Request IDs, readiness, safe 500s, and that blocking handlers are not
coroutines (they must run in the threadpool, not on the event loop).
"""
from __future__ import annotations

import inspect

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient

from api import __version__
from api.routes import datasets
from api.server import app


@pytest.fixture()
def client():
    return TestClient(app, raise_server_exceptions=False)


def test_health_reports_version(client):
    body = client.get("/api/health").json()
    assert body == {"status": "online", "service": "voyage-api", "version": __version__}


def test_request_id_is_generated_and_echoed(client):
    generated = client.get("/api/datasets/stats").headers["X-Request-ID"]
    assert len(generated) == 16
    echoed = client.get("/api/datasets/stats", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"]
    assert echoed == "abc-123"
    unsafe = client.get("/api/datasets/stats", headers={"X-Request-ID": "x\nInjected: 1"}).headers["X-Request-ID"]
    assert unsafe != "x\nInjected: 1"


def test_readiness(client):
    res = client.get("/api/ready")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ready"
    assert body["checks"]["processed_dir_writable"] is True
    assert body["checks"]["manifest_present"] is True


def test_unhandled_errors_do_not_leak_internals(client):
    router = APIRouter()

    @router.get("/api/__boom")
    def boom():
        raise RuntimeError("secret internal detail")

    # Insert ahead of the SPA catch-all route (present when the dashboard is built).
    app.router.routes[0:0] = router.routes
    try:
        res = client.get("/api/__boom", headers={"X-Request-ID": "trace-me"})
        assert res.status_code == 500
        assert res.json() == {"detail": "Internal server error", "request_id": "trace-me"}
        assert "secret" not in res.text
    finally:
        app.router.routes = [r for r in app.router.routes if getattr(r, "path", "") != "/api/__boom"]


@pytest.mark.parametrize("handler", ["get_pair_image", "get_pair_crop", "upload_dataset_files", "get_pair"])
def test_blocking_handlers_run_in_threadpool(handler):
    assert not inspect.iscoroutinefunction(getattr(datasets, handler))
