"""`/api/status` hot-path caches: one gateway-config parse and one state.db session scan per
10 s window instead of one per ~1 s desktop poll.

Measured before the caches (Pi 4B, ``HERMES_HOME=~/.hermes``): ``load_gateway_config()``
~215 ms warm / ~15 s on the first call after a restart, ``_count_status_active_sessions()``
~120 ms warm / ~3.4 s cold, both paid again on every poll. The TTL window matches the sibling
``_collect_profile_gateway_topology_cached`` scan, so response fields keep their meaning and
config edits surface within one window.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import gateway.config as _gateway_config
import hermes_cli.config as _hermes_config
import gateway.status as _gw_status
import hermes_cli.web_server_gateway as _wsg
from hermes_cli import web_server
from hermes_cli.web_routers import status as _status


class _PlatformName:
    def __init__(self, value: str) -> None:
        self.value = value


class _FakeGatewayConfig:
    def __init__(self, names: list[str]) -> None:
        self._names = list(names)

    def get_connected_platforms(self) -> list[_PlatformName]:
        return [_PlatformName(name) for name in self._names]


def _reset_configured_platforms_cache() -> None:
    with _wsg._CONFIGURED_PLATFORMS_CACHE_LOCK:
        _wsg._CONFIGURED_PLATFORMS_CACHE.update(ts=0.0, data=None, fn=None)


def _reset_active_sessions_cache() -> None:
    with _status._STATUS_ACTIVE_SESSIONS_CACHE_LOCK:
        _status._STATUS_ACTIVE_SESSIONS_CACHE.update(ts=0.0, data=None, fn=None)


def _age_configured_platforms_cache() -> None:
    _wsg._CONFIGURED_PLATFORMS_CACHE["ts"] -= _wsg._CONFIGURED_PLATFORMS_CACHE_TTL + 1.0


def _age_active_sessions_cache() -> None:
    _status._STATUS_ACTIVE_SESSIONS_CACHE["ts"] -= _status._STATUS_ACTIVE_SESSIONS_TTL + 1.0


def _reset_config_version_cache() -> None:
    with _status._CONFIG_VERSION_CACHE_LOCK:
        _status._CONFIG_VERSION_CACHE.update(ts=0.0, data=None, fn=None)


def _age_config_version_cache() -> None:
    _status._CONFIG_VERSION_CACHE["ts"] -= _status._CONFIG_VERSION_TTL + 1.0


@pytest.fixture(autouse=True)
def _clean_caches():
    """Module-level TTL caches: never let one test's entry (or its producer identity) leak."""
    _wsg._invalidate_status_caches()
    _reset_active_sessions_cache()
    _reset_config_version_cache()
    yield
    _wsg._invalidate_status_caches()
    _reset_active_sessions_cache()
    _reset_config_version_cache()


def _counting_loader(calls: list[int], names: list[str], delay: float = 0.0):
    def _load(*_a, **_k):
        if delay:
            # The delay is the behaviour under test: the concurrent-collapse test needs the
            # first loader to stay in flight while the other polls arrive.
            time.sleep(delay)  # health: allow HX013 -- a simulated slow loader the concurrent-collapse test races against
        calls.append(1)
        return _FakeGatewayConfig(names)

    return _load


# --- gateway config parse ----------------------------------------------------------------


def test_load_gateway_config_runs_once_per_ttl_window(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(_gateway_config, "load_gateway_config",
                        _counting_loader(calls, ["discord", "telegram"]))

    first = _wsg._load_configured_gateway_platforms()
    for _ in range(19):  # a 20-poll window of the ~1 s desktop poll
        assert _wsg._load_configured_gateway_platforms() == first

    assert len(calls) == 1, f"config parsed {len(calls)}x for 20 polls"
    assert first == {"discord", "telegram"}


def test_returned_set_is_a_copy_so_callers_cannot_poison_the_cache(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(_gateway_config, "load_gateway_config", _counting_loader(calls, ["discord"]))

    leaked = _wsg._load_configured_gateway_platforms()
    leaked.clear()
    leaked.add("slack")

    assert _wsg._load_configured_gateway_platforms() == {"discord"}
    assert len(calls) == 1


def test_configured_platforms_rescan_after_ttl(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(_gateway_config, "load_gateway_config", _counting_loader(calls, ["discord"]))

    _wsg._load_configured_gateway_platforms()
    _age_configured_platforms_cache()
    _wsg._load_configured_gateway_platforms()

    assert len(calls) == 2


def test_concurrent_polls_collapse_onto_one_parse(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(_gateway_config, "load_gateway_config",
                        _counting_loader(calls, ["discord"], delay=0.05))
    results: list[set[str]] = []

    threads = [threading.Thread(target=lambda: results.append(_wsg._load_configured_gateway_platforms()))
               for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(calls) == 1
    assert len(results) == 8 and all(result == {"discord"} for result in results)


def test_config_edit_is_reflected_within_one_ttl(tmp_path, monkeypatch):
    """A real config.yaml edit surfaces on the first poll after the window, and not before it."""
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("DISCORD_BOT_TOKEN", "TELEGRAM_BOT_TOKEN", "SLACK_BOT_TOKEN", "GATEWAY_RELAY_URL"):
        monkeypatch.delenv(name, raising=False)
    config_path = home / "config.yaml"
    config_path.write_text(
        "platforms:\n  discord:\n    enabled: true\n    token: 'tok-discord-1'\n", encoding="utf-8")

    assert _wsg._load_configured_gateway_platforms() == {"discord"}

    config_path.write_text(
        "platforms:\n  discord:\n    enabled: true\n    token: 'tok-discord-1'\n"
        "  telegram:\n    enabled: true\n    token: 'tok-telegram-1'\n", encoding="utf-8")

    # Still inside the window: the previous answer is served (bounded staleness, not a stale poll).
    assert _wsg._load_configured_gateway_platforms() == {"discord"}

    _age_configured_platforms_cache()
    assert _wsg._load_configured_gateway_platforms() == {"discord", "telegram"}


def test_platform_cache_never_cross_serves_another_profile_home(tmp_path, monkeypatch):
    """``?profile=`` polls run under a task-local home; the slot is keyed on it, never shared."""
    homes = {}
    for name, body in (("a", "  discord:\n    enabled: true\n    token: 'tok-discord-1'\n"),
                       ("b", "  telegram:\n    enabled: true\n    token: 'tok-telegram-1'\n")):
        home = tmp_path / name
        home.mkdir()
        (home / "config.yaml").write_text(f"platforms:\n{body}", encoding="utf-8")
        homes[name] = home
    for env_name in ("DISCORD_BOT_TOKEN", "TELEGRAM_BOT_TOKEN", "SLACK_BOT_TOKEN", "GATEWAY_RELAY_URL"):
        monkeypatch.delenv(env_name, raising=False)

    monkeypatch.setenv("HERMES_HOME", str(homes["a"]))
    assert _wsg._load_configured_gateway_platforms() == {"discord"}

    monkeypatch.setenv("HERMES_HOME", str(homes["b"]))
    assert _wsg._load_configured_gateway_platforms() == {"telegram"}

    monkeypatch.setenv("HERMES_HOME", str(homes["a"]))
    assert _wsg._load_configured_gateway_platforms() == {"discord"}


def test_invalidate_status_caches_forces_the_next_poll_to_reread(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(_gateway_config, "load_gateway_config", _counting_loader(calls, ["discord"]))

    _wsg._load_configured_gateway_platforms()
    _wsg._invalidate_status_caches()
    _wsg._load_configured_gateway_platforms()

    assert len(calls) == 2


# --- active session count ----------------------------------------------------------------


def test_active_session_count_is_cached_within_ttl(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(_status, "_count_status_active_sessions",
                        lambda: calls.append(1) or 3)

    assert _status._count_status_active_sessions_cached() == 3
    assert _status._count_status_active_sessions_cached() == 3

    assert len(calls) == 1


def test_active_session_count_rescans_after_ttl(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(_status, "_count_status_active_sessions",
                        lambda: calls.append(1) or 0)

    assert _status._count_status_active_sessions_cached() == 0  # a zero count is still a hit
    assert _status._count_status_active_sessions_cached() == 0
    assert len(calls) == 1

    _age_active_sessions_cache()
    assert _status._count_status_active_sessions_cached() == 0
    assert len(calls) == 2


# --- config-version stamp ----------------------------------------------------------------


def test_config_version_parse_runs_once_per_ttl_window(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(_hermes_config, "check_config_version",
                        lambda: calls.append(1) or (37, 37))

    assert _status._config_version_cached() == (37, 37)
    for _ in range(19):
        assert _status._config_version_cached() == (37, 37)

    assert len(calls) == 1


def test_config_version_rescan_after_ttl(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(_hermes_config, "check_config_version",
                        lambda: calls.append(1) or (37, 37))

    _status._config_version_cached()
    _age_config_version_cache()
    _status._config_version_cached()

    assert len(calls) == 2


def test_config_version_monkeypatch_is_not_masked_by_a_cached_stamp(monkeypatch):
    """The cache keys on the resolved function, so swapping the producer is a miss."""
    module = _hermes_config
    monkeypatch.setattr(module, "check_config_version", lambda: (1, 37))
    assert _status._config_version_cached() == (1, 37)

    monkeypatch.setattr(module, "check_config_version", lambda: (37, 37))
    assert _status._config_version_cached() == (37, 37)


def test_config_version_edit_is_reflected_within_one_ttl(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    config_path = home / "config.yaml"
    config_path.write_text("_config_version: 12\n", encoding="utf-8")

    stamp, latest = _status._config_version_cached()
    assert (stamp, isinstance(latest, int)) == (12, True)

    config_path.write_text("_config_version: 37\n", encoding="utf-8")
    assert _status._config_version_cached()[0] == 12  # inside the window: bounded staleness

    _age_config_version_cache()
    assert _status._config_version_cached()[0] == 37


# --- the endpoint itself -----------------------------------------------------------------
RUNTIME = {"gateway_state": "running", "updated_at": "2026-01-01T00:00:00+00:00",
           "platforms": {name: {"state": "connected", "updated_at": "2026-01-01T00:00:00+00:00"}
                         for name in ("discord", "telegram")}}

DISCORD_ONLY_CONFIG = "platforms:\n  discord:\n    enabled: true\n    token: 'tok-discord-1'\n"
DISCORD_AND_TELEGRAM_CONFIG = (
    DISCORD_ONLY_CONFIG
    + "  telegram:\n    enabled: true\n    token: 'tok-telegram-1'\n")


@pytest.fixture
def status_home(tmp_path, monkeypatch):
    """A throwaway HERMES_HOME whose config.yaml the platform set is read from."""
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("DISCORD_BOT_TOKEN", "TELEGRAM_BOT_TOKEN", "SLACK_BOT_TOKEN", "GATEWAY_RELAY_URL"):
        monkeypatch.delenv(name, raising=False)
    (home / "config.yaml").write_text(DISCORD_ONLY_CONFIG, encoding="utf-8")
    return home


@pytest.fixture
def status_client(status_home, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(status_home))
    for key, value in (("bound_host", "127.0.0.1"), ("bound_port", 9133), ("auth_required", False),
                       ("trusted_public_hosts", frozenset())):
        monkeypatch.setattr(web_server.app.state, key, value, raising=False)
    monkeypatch.setattr(_gw_status, "get_running_pid_cached", lambda *a, **k: 4242)
    monkeypatch.setattr(_gw_status, "read_runtime_status", lambda *a, **k: dict(RUNTIME))
    monkeypatch.setattr(_wsg, "_collect_profile_gateway_topology_cached", lambda: {
        "profiles": ["default"], "parked_profiles": [], "gateway_mode": "single",
        "gateways": [], "multiplex_standalone_reason": None})
    monkeypatch.setattr(_status, "_count_status_active_sessions", lambda: 2)
    monkeypatch.setattr(_status, "_advisory_pressure", _async_noop)
    # No ``with`` (no lifespan): these tests exercise the route, and the standalone lifespan's
    # interrupted-update settle probes the real install tree.
    yield TestClient(web_server.app, base_url="http://127.0.0.1:9133")


async def _async_noop(*_a, **_k):
    return None


def test_status_endpoint_parses_gateway_config_once_across_polls(status_client, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(_gateway_config, "load_gateway_config", _counting_loader(calls, ["discord"]))

    first = status_client.get("/api/status")
    assert first.status_code == 200, first.text
    assert first.json()["gateway_platforms"].keys() == {"discord"}

    second = status_client.get("/api/status")
    assert second.status_code == 200, second.text
    assert second.json()["gateway_platforms"].keys() == {"discord"}

    # One parse for two polls: the second poll made zero load_gateway_config() calls.
    assert len(calls) == 1


def test_status_endpoint_reflects_a_config_edit_within_one_ttl(status_client, status_home):
    """The real acceptance shape: edit config.yaml, re-poll. Stale inside the window, fresh after."""
    first = status_client.get("/api/status").json()
    assert set(first["gateway_platforms"]) == {"discord"}  # telegram is not configured

    (status_home / "config.yaml").write_text(DISCORD_AND_TELEGRAM_CONFIG, encoding="utf-8")

    assert set(status_client.get("/api/status").json()["gateway_platforms"]) == {"discord"}

    _age_configured_platforms_cache()
    assert set(status_client.get("/api/status").json()["gateway_platforms"]) == {"discord", "telegram"}


def test_status_endpoint_reports_the_cached_session_count(status_client):
    body = status_client.get("/api/status").json()
    assert body["active_sessions"] == 2
