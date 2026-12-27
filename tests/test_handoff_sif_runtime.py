"""Handoff tools return normally over MCP for a network created from a SIF."""

import os
import subprocess
import sys

import pytest


def test_sif_handoff_chain_over_mcp(tmp_path):
    environment = os.environ.copy()
    environment["XDG_CONFIG_HOME"] = str(tmp_path / "config")
    completed = subprocess.run(
        [sys.executable, "-m", "tests.handoff_sif_workflow"], env=environment,
        capture_output=True, text=True, timeout=120,
    )
    if completed.returncode == 77 and not environment.get("NEKO_WAVE2_REQUIRED"):
        pytest.skip("Installed NeKo predates Wave 2.")
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    assert "SIF_HANDOFF_WORKFLOW_OK" in completed.stdout
