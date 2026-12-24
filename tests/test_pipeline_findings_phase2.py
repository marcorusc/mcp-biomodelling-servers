"""Determinism, cleanup and session-default fixes from the pipeline-run findings."""
import pandas as pd
import pytest

from MaBoSS.services.artifacts import _stable_node_columns
from MaBoSS.session_manager import MaBoSSSession, discard_engine_files
from NeKo.session_manager import NeKoSessionManager
from NeKo.src.helpers import sanitize_bnet_file


def test_nodes_table_has_every_output_in_model_order():
    table = pd.DataFrame({"C": [0.5], "A": [0.25]})
    stable = _stable_node_columns(table, ["A", "B", "C"])
    assert list(stable.columns) == ["A", "B", "C"]
    assert stable["B"].tolist() == [0.0]
    assert list(_stable_node_columns(table, None).columns) == ["A", "C"]


class _Result:
    def __init__(self, directory):
        self.engine_directory = directory


def test_engine_folder_is_removed_when_result_is_replaced(tmp_path):
    first = tmp_path / "maboss-run-1"
    first.mkdir()
    (first / "input.bnd").write_text("x")
    kept = tmp_path / "user-folder"
    kept.mkdir()
    session = MaBoSSSession(session_id="s")
    session.set_result(_Result(first))
    session.set_result(_Result(kept))
    assert not first.exists()
    discard_engine_files(_Result(kept))
    assert kept.exists()


def test_outputs_keep_the_callers_order():
    class Network:
        def get_output(self):
            return ["A", "B", "C"]

    session = MaBoSSSession(session_id="s")
    session.sim = type("Sim", (), {"network": Network()})()
    session.output_order = ["C", "A", "gone"]
    assert session.ordered_outputs() == ["C", "A", "B"]


def test_bnet_rules_are_sorted_and_newline_terminated(tmp_path):
    path = tmp_path / "model.bnet"
    path.write_text("# model in BoolNet format\ntargets, factors\nZ, A\nA, !Z\nM, A & Z")
    sanitize_bnet_file(str(path))
    assert path.read_text() == "A, !Z\nM, A & Z\nZ, A\n"


def test_neko_default_is_not_switched_after_delete():
    manager = NeKoSessionManager()
    other = manager.create_session(set_as_default=False)
    default = manager.create_session()
    manager.delete_session(default)
    assert manager.get_default_session_id() is None
    with pytest.raises(KeyError, match="was closed or evicted"):
        manager.ensure_session()
    assert manager.ensure_session(other).session_id == other
    manager.set_default(other)
    assert manager.ensure_session().session_id == other
