"""scripts/profile_retention.py scans the real Hermes home and is dry-run by default.

Regression for the landing review of t_c327966a: the entry point anchored on
``get_hermes_home()``, which a profile worker / profile-scoped gateway / cron tick
sets to ``profiles/<name>``. A run there scanned ``profiles/<name>/profiles`` and
reported 0 bytes for the real tree -- a cron job that succeeds forever while the
cache and checkpoint ceilings stay unenforced.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "profile_retention.py"


def _load():
    spec = importlib.util.spec_from_file_location("profile_retention", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_default_home_is_the_real_home_not_the_profile_scoped_one(tmp_path, monkeypatch):
    mod = _load()
    real = tmp_path / "real-home"
    profile = real / ".hermes" / "profiles" / "builder"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(real))
    monkeypatch.delenv("HERMES_REAL_HOME", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(profile))

    assert mod.hermes_home(None) == real / ".hermes"


def test_explicit_hermes_home_wins(tmp_path):
    mod = _load()
    explicit = tmp_path / "elsewhere"

    assert mod.hermes_home(explicit) == explicit


def test_dry_run_is_an_accepted_alias_of_the_default(tmp_path):
    mod = _load()
    args = mod._parse_args(["--dry-run", "--profiles-root", str(tmp_path)])

    assert args.apply is False
    assert args.dry_run is True


def test_apply_and_dry_run_cannot_be_combined():
    mod = _load()

    with pytest.raises(SystemExit):
        mod._parse_args(["--apply", "--dry-run"])
