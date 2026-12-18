"""Exercise real Universe loaders separately from the protocol suite's stubs."""

import os
import subprocess
import sys

import pytest
from pydantic import ValidationError

from NeKo.contracts import UniverseSource


@pytest.mark.parametrize("options", [
    {"provider": "omnipath", "organism": "mouse"},
    {"provider": "signor", "representation": "phosphosite"},
    {"provider": "psp", "unknown_option": True},
    {"provider": "phosphosignor", "identifiers": "guess"},
    {"provider": "psp", "normalize_entities": False},
    {"provider": "omnipath", "normalize_entities": False},
])
def test_provider_options_reject_unsupported_combinations(options):
    with pytest.raises(ValidationError):
        UniverseSource.model_validate(options)


@pytest.mark.parametrize("provider", ["signor", "phosphosignor"])
@pytest.mark.parametrize("normalize_entities", [False, True])
def test_signor_entity_normalization_option(provider, normalize_entities):
    source = UniverseSource.model_validate({"provider": provider, "normalize_entities": normalize_entities})
    assert source.model_dump(exclude_none=True) == {"provider": provider, "normalize_entities": normalize_entities}


@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_real_universe_workflow(tmp_path, mode):
    environment = dict(os.environ, MPLBACKEND="Agg", PYPATH_LOG=str(tmp_path / "pypath.log"),
                       NEKO_CACHE_DIR=str(tmp_path / "neko-cache"))
    completed = subprocess.run(
        [sys.executable, "-m", "tests.neko_universe_workflow", mode],
        capture_output=True, text=True, timeout=120, env=environment,
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    assert "NEKO_UNIVERSES_OK" in completed.stdout
