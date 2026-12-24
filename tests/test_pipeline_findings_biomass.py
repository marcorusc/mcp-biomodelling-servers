"""BioMASS fixes for findings from recorded agent pipeline runs (2.6.0)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from BioMASS import server
from BioMASS.contracts import (
    Condition,
    ModelConfiguration,
    Quantity,
    ReactionRecord,
    SimulationScenario,
)
from tests.test_biomass_workflow import ENZYME, handoff, manager  # noqa: F401


def _records_session(tmp_path):
    export = handoff(tmp_path)
    sid = server.create_session().session_id
    server.import_neko_handoff(export.manifest_file.path, sid)
    server.set_reactions(
        [
            ReactionRecord(reaction_id="bind", statement=ENZYME.splitlines()[0], status="assumed",
                           assumption="Test fixture."),
            ReactionRecord(reaction_id="catalysis", statement=ENZYME.splitlines()[1], status="assumed",
                           assumption="Test fixture."),
        ],
        sid,
    )
    return sid


def test_empty_condition_is_a_baseline(manager, tmp_path):  # noqa: F811
    sid = _records_session(tmp_path)
    server.configure_model(
        ModelConfiguration(time_span=(0, 10), conditions=[Condition(name="control")]), sid
    )
    generated = server.generate_model(session_id=sid)
    assert "@sim condition control: pass" in (manager.directory(sid) / generated.revision / "model.txt").read_text()
    result = server.run_simulation(SimulationScenario(name="baseline"), session_id=sid)
    assert [c["name"] for c in result.details["conditions"]] == ["control"]


def test_calibrated_origin_is_accepted_and_kept(manager, tmp_path):  # noqa: F811
    sid = _records_session(tmp_path)
    configuration = ModelConfiguration(
        time_span=(0, 10), parameters={"kf1": Quantity(value=0.03, origin="calibrated")}
    )
    document = server.configure_model(configuration, sid).document
    assert document.configuration.parameters["kf1"].origin == "calibrated"
    server.generate_model(session_id=sid)
    run = server.run_simulation(SimulationScenario(name="fit"), session_id=sid)
    saved = json.loads(next(Path(f.path) for f in run.files if f.name == "simulation.json").read_text())
    assert saved["parameters"]["kf1"]["origin"] == "calibrated"


def test_solver_and_versions_are_recorded_in_files_only(manager, tmp_path):  # noqa: F811
    sid = server.create_session().session_id
    server.import_text(ENZYME, session_id=sid)
    generated = server.generate_model(session_id=sid)
    assert "versions" not in generated.details
    summary = json.loads((manager.directory(sid) / generated.revision / "model_summary.json").read_text())
    assert set(summary["versions"]) == {"biomass", "numpy", "scipy"}
    run = server.run_simulation(SimulationScenario(name="enzyme"), session_id=sid)
    assert "solver" not in run.details and "versions" not in run.details
    saved = json.loads(next(Path(f.path) for f in run.files if f.name == "simulation.json").read_text())
    assert saved["solver"] == {"method": "LSODA", "rtol": 1e-8, "atol": 1e-8}
    assert set(saved["versions"]) == {"biomass", "numpy", "scipy"}
    bundle = server.export_model_bundle(session_id=sid)
    with zipfile.ZipFile(bundle.details["bundle"]) as archive:
        pins = archive.read("requirements.txt").decode().splitlines()
    assert [line.split("==")[0] for line in pins] == ["biomass", "numpy", "scipy"]


@pytest.mark.parametrize("call", ["configure_model", "set_reactions", "import_text"])
def test_stale_expected_version_is_rejected(manager, tmp_path, call):  # noqa: F811
    if call == "import_text":
        sid = server.create_session().session_id
        server.import_text(ENZYME, session_id=sid)
        arguments = {"text": ENZYME}
    else:
        sid = _records_session(tmp_path)
        arguments = (
            {"configuration": ModelConfiguration(time_span=(0, 10))}
            if call == "configure_model"
            else {"reactions": server.inspect_model(sid).document.reactions}
        )
    current = server.inspect_model(sid).document.version
    with pytest.raises(ValueError, match="Stale document version"):
        getattr(server, call)(session_id=sid, expected_version=current - 1, **arguments)
    assert server.inspect_model(sid).document.version == current
    updated = getattr(server, call)(session_id=sid, expected_version=current, **arguments)
    assert updated.document.version == current + 1


def test_versions_reported_at_start_and_change_warned_on_restore(manager):  # noqa: F811
    created = server.create_session()
    assert set(created.versions) == {"mcp-biomodelling-servers", "biomass"}
    assert created.version_warnings == []
    sid = created.session_id
    versions_path = manager.directory(sid) / "session_versions.json"
    recorded = json.loads(versions_path.read_text())
    assert recorded == created.versions
    assert "versions" not in json.loads((manager.directory(sid) / "session_meta.json").read_text())
    recorded["biomass"] = "0.0.1"
    versions_path.write_text(json.dumps(recorded))
    assert server.list_artifact_sessions().count == 1
    server.close_session(sid)
    restored = server.restore_session(sid)
    assert restored.version_warnings == [
        f"biomass was 0.0.1 when this session was created and is {created.versions['biomass']} now"
    ]


def test_each_value_is_assigned_once_in_generated_code(manager):  # noqa: F811
    import ast

    sid = server.create_session().session_id
    server.import_text(ENZYME, session_id=sid)
    server.configure_model(ModelConfiguration(parameters={"kf1": Quantity(value=0.004)}), sid)
    generated = server.generate_model(session_id=sid)
    ode = next((manager.directory(sid) / generated.revision).rglob("ode.py"))
    functions = {n.name: n for n in ast.walk(ast.parse(ode.read_text())) if isinstance(n, ast.FunctionDef)}
    targets = [ast.unparse(n.targets[0]) for n in functions["param_values"].body if isinstance(n, ast.Assign)]
    assert targets.count("x[C.kf1]") == 1
    assert "x[C.kf1] = 0.004" in ast.unparse(functions["param_values"])


def test_closing_the_default_does_not_switch_to_another_session(manager):  # noqa: F811
    other = manager.create(set_as_default=False).session_id
    default = manager.create().session_id
    manager.close(None)
    with pytest.raises(ValueError, match=f"default BioMASS session {default} was closed"):
        with manager.use(None):
            pass
    with manager.use(other) as sess:
        assert sess.session_id == other
