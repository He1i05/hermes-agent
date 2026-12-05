"""GET /board serialized-payload cache: watermark keying, off-loop encoding, 304 revalidation.

The route used to hand a ~8 MB ``dict`` back from an ``async def``, so FastAPI encoded it on
the dashboard's event loop; these tests pin the replacement contract: a repeated read of an
unchanged board is served from the stored bytes without re-reading the board, and the encode
never runs on the loop.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import threading
from pathlib import Path

import anyio
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb

BOARD_PATH = "/api/plugins/kanban/board"
TASKS_PATH = "/api/plugins/kanban/tasks"


def _load_plugin_module():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("hermes_dashboard_plugin_kanban_cache_test", plugin_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    mod = _load_plugin_module()
    # Count real board reads; the module's own _BOARD_COMPUTE_COUNT counts encodes.
    reads: list[int] = []
    original = kb.list_tasks

    def counting_list_tasks(*args, **kwargs):
        reads.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(kb, "list_tasks", counting_list_tasks)
    mod._test_board_reads = reads
    return mod


@pytest.fixture
def app(plugin):
    application = FastAPI()
    application.include_router(plugin.router, prefix="/api/plugins/kanban")
    return application


@pytest.fixture
def client(app):
    return TestClient(app)


def _titles(payload: dict) -> set[str]:
    return {task["title"] for column in payload["columns"] for task in column["tasks"]}


def _create_task(client, title: str, **extra) -> str:
    r = client.post(TASKS_PATH, json={"title": title, **extra})
    assert r.status_code == 200, r.text
    return r.json()["task"]["id"]


# ---------------------------------------------------------------------------
# Hit / miss keyed on the task_events watermark
# ---------------------------------------------------------------------------

def test_second_read_of_an_unchanged_board_recomputes_nothing(plugin, client):
    _create_task(client, "cached-card")

    first = client.get(BOARD_PATH)
    assert first.status_code == 200
    assert first.headers["x-board-cache"] == "miss"
    assert plugin._BOARD_COMPUTE_COUNT == 1
    assert len(plugin._test_board_reads) == 1

    second = client.get(BOARD_PATH)
    assert second.status_code == 200
    assert second.headers["x-board-cache"] == "hit"
    # The whole point: no board read, no re-encode, identical bytes.
    assert plugin._BOARD_COMPUTE_COUNT == 1
    assert len(plugin._test_board_reads) == 1
    assert second.content == first.content
    assert second.json()["latest_event_id"] == first.json()["latest_event_id"]
    assert plugin._BOARD_HIT_COUNT == 1


def test_a_new_event_invalidates_the_entry(plugin, client):
    _create_task(client, "first-card")
    assert client.get(BOARD_PATH).headers["x-board-cache"] == "miss"
    assert client.get(BOARD_PATH).headers["x-board-cache"] == "hit"

    _create_task(client, "second-card")

    refreshed = client.get(BOARD_PATH)
    assert refreshed.headers["x-board-cache"] == "miss"
    assert plugin._BOARD_COMPUTE_COUNT == 2
    assert _titles(refreshed.json()) == {"first-card", "second-card"}


def test_expired_entry_is_recomputed_even_without_new_events(plugin, client, monkeypatch):
    _create_task(client, "ttl-card")
    assert client.get(BOARD_PATH).headers["x-board-cache"] == "miss"

    # The TTL is the only escape hatch for an out-of-band write that emitted no event.
    monkeypatch.setattr(plugin, "_BOARD_CACHE_TTL_SECONDS", -1.0)
    assert client.get(BOARD_PATH).headers["x-board-cache"] == "miss"
    assert plugin._BOARD_COMPUTE_COUNT == 2


def test_each_filter_combination_is_its_own_entry(plugin, client):
    _create_task(client, "acme-card", tenant="acme")
    _create_task(client, "globex-card", tenant="globex")

    assert client.get(f"{BOARD_PATH}?tenant=acme").headers["x-board-cache"] == "miss"
    assert client.get(f"{BOARD_PATH}?tenant=acme").headers["x-board-cache"] == "hit"
    assert client.get(f"{BOARD_PATH}?tenant=globex").headers["x-board-cache"] == "miss"
    assert client.get(BOARD_PATH).headers["x-board-cache"] == "miss"
    assert client.get(BOARD_PATH).headers["x-board-cache"] == "hit"

    assert _titles(client.get(f"{BOARD_PATH}?tenant=acme").json()) == {"acme-card"}
    assert _titles(client.get(BOARD_PATH).json()) == {"acme-card", "globex-card"}
    assert plugin._BOARD_COMPUTE_COUNT == 3


def test_entry_store_stays_bounded(plugin, client, monkeypatch):
    monkeypatch.setattr(plugin, "_BOARD_CACHE_MAX_ENTRIES", 1)
    _create_task(client, "acme-card", tenant="acme")
    _create_task(client, "globex-card", tenant="globex")

    client.get(f"{BOARD_PATH}?tenant=acme")
    client.get(f"{BOARD_PATH}?tenant=globex")
    assert len(plugin._BOARD_CACHE) == 1
    # Evicting the older key must not corrupt what is served now.
    assert _titles(client.get(f"{BOARD_PATH}?tenant=globex").json()) == {"globex-card"}


# ---------------------------------------------------------------------------
# Revalidation (304) and the encode leaving the event loop
# ---------------------------------------------------------------------------

def test_if_none_match_short_circuits_to_304(client):
    _create_task(client, "revalidated-card")
    first = client.get(BOARD_PATH)
    etag = first.headers["etag"]
    assert etag and etag.startswith('W/"')

    unchanged = client.get(BOARD_PATH, headers={"If-None-Match": etag})
    assert unchanged.status_code == 304
    assert unchanged.content == b""
    assert unchanged.headers["etag"] == etag
    assert unchanged.headers["x-board-cache"] == "hit"

    # A validator for a different board state must still get the bytes.
    stale = client.get(BOARD_PATH, headers={"If-None-Match": 'W/"1-nope"'})
    assert stale.status_code == 200
    assert stale.json()["columns"]


def test_encoding_happens_off_the_event_loop(plugin, app):
    """The serialize step must run on a worker thread, never the loop."""
    loop_threads: list[int] = []
    encode_threads: list[int] = []

    @app.get("/probe/loop-thread")
    async def probe_loop_thread():
        loop_threads.append(threading.get_ident())
        return {"ok": True}

    real_store = plugin._board_payload_store

    def recording_store(key, payload):
        encode_threads.append(threading.get_ident())
        return real_store(key, payload)

    plugin._board_payload_store = recording_store

    with TestClient(app) as c:
        _create_task(c, "encoded-card")
        assert c.get("/probe/loop-thread").status_code == 200
        assert c.get(BOARD_PATH).status_code == 200
        assert c.get("/probe/loop-thread").status_code == 200

    plugin._board_payload_store = real_store
    assert encode_threads, "the board payload was never encoded"
    assert loop_threads
    assert set(encode_threads).isdisjoint(loop_threads)


def test_store_serialises_non_json_values_like_the_old_route(plugin):
    """The jsonable_encoder fallback keeps datetime/Enum payloads working."""
    import datetime
    import enum

    class Color(enum.Enum):
        RED = "red"

    body = plugin._board_payload_store(
        ("unit-test-db", "", False, "", ""),
        {"latest_event_id": 7, "when": datetime.datetime(2026, 12, 5, 12, 0, 0), "color": Color.RED},
    ).body
    payload = json.loads(body)
    assert payload["when"] == "2026-12-05T12:00:00"
    assert payload["color"] == "red"
    assert payload["latest_event_id"] == 7


# ---------------------------------------------------------------------------
# A concurrent burst shares one recompute
# ---------------------------------------------------------------------------

@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_concurrent_burst_recomputes_the_board_once(plugin, app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://cache-burst") as c:
        created = await c.post(TASKS_PATH, json={"title": "burst-card"})
        assert created.status_code == 200, created.text

        async def one_reader():
            return await c.get(BOARD_PATH)

        responses = await asyncio.gather(*(one_reader() for _ in range(8)))

    assert all(r.status_code == 200 for r in responses)
    assert plugin._BOARD_COMPUTE_COUNT == 1
    assert len(plugin._test_board_reads) == 1
    assert {r.content for r in responses} == {responses[0].content}
    assert sum(1 for r in responses if r.headers["x-board-cache"] == "miss") == 1
