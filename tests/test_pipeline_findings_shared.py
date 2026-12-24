"""Shared fixes for findings from recorded agent pipeline runs (2.6.0)."""

import hashlib

from mcp_biomodelling_servers.structured_outputs import artifact_file_summary
from mcp_biomodelling_servers.versions import (
    package_versions,
    version_changes,
    versions_line,
)


def test_artifact_summary_carries_the_file_hash(tmp_path):
    path = tmp_path / "model.xml"
    path.write_bytes(b"<PhysiCell_settings/>\n")
    summary = artifact_file_summary(path, session_id="s")
    assert summary.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert artifact_file_summary(tmp_path / "missing.xml", session_id="s").sha256 is None


def test_versions_and_changes():
    current = package_versions("MaBoSS")
    assert list(current) == ["mcp-biomodelling-servers", "maboss", "cmaboss"]
    assert versions_line({"a": "1", "b": "2"}) == "Versions: a 1, b 2"
    assert version_changes(None, current) == []
    assert version_changes(dict(current), current) == []
    assert version_changes({"maboss": "0.0"}, {"maboss": "0.8"}) == [
        "maboss was 0.0 when this session was created and is 0.8 now"]
