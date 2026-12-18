"""Lossless external table parsing, before NeKo or pandas can normalize input."""

import csv
import io
import json

import pytest

from NeKo.services import universes
from NeKo.services.universes import read_table, write_snapshot


@pytest.mark.parametrize("resource_format,delimiter", [("csv", ","), ("tsv", "\t")])
@pytest.mark.parametrize("header,rows", [
    (["source", "target", "effect", "effect"], [["ID:A", "ID:B", "+", "-"]]),
    (["source", "source", "effect"], [["ID:A", "ID:B", "+"]]),
    (["source", "target", "effect"], [["ID:A", "ID:B", "+", "-"]]),
    (["source", "target", "effect"], [["ID:A", "ID:B", "+"], ["ID:A", "ID:B", "+", "-"]]),
    (["source", "target", "effect"], [["ID:A", "ID:B"]]),
    (["source", "target", "effect"], [["ID:A", "ID:B", "+"], ["ID:A", "ID:B"]]),
    (["source", "target", ""], [["ID:A", "ID:B", "+"]]),
    (["source", "target", " "], [["ID:A", "ID:B", "+"]]),
])
def test_delimited_rejects_duplicate_empty_headers_and_wrong_record_width(resource_format, delimiter, header, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter=delimiter)
    writer.writerow(header)
    writer.writerows(rows)
    with pytest.raises(ValueError):
        read_table(stream.getvalue().encode(), resource_format)


@pytest.mark.parametrize("resource_format,delimiter", [("csv", ","), ("tsv", "\t")])
@pytest.mark.parametrize("tail", ['"unterminated', '"quoted"junk'])
def test_delimited_rejects_malformed_quotes(resource_format, delimiter, tail):
    text = delimiter.join(["source", "target", "effect"]) + "\n"
    text += delimiter.join(["ID:A", "ID:B", tail])
    with pytest.raises(ValueError, match="record"):
        read_table(text.encode(), resource_format)


@pytest.mark.parametrize("resource_format,delimiter", [("csv", ","), ("tsv", "\t")])
def test_delimited_preserves_quoted_evidence_and_literal_strings(resource_format, delimiter):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter=delimiter, lineterminator="\r\n")
    header = ["source", "target", "effect", "references", "optional"]
    evidence = 'évidence,\t"quoted"\r\nsecond line ' + "x" * 150_000
    writer.writerow(header)
    writer.writerow(["00123", "NA", "+", evidence, ""])
    writer.writerow([])  # Truly blank logical records are ignored.
    table = read_table(("\ufeff" + stream.getvalue()).encode(), resource_format)
    assert list(table.columns) == header
    assert table.to_dict("records") == [dict(zip(header, ["00123", "NA", "+", evidence, ""], strict=True))]


@pytest.mark.parametrize("extra", ["effect", "references", "resource_metadata"])
@pytest.mark.parametrize("last_row", [False, True])
def test_json_declared_columns_never_discard_fields(extra, last_row):
    row = {"source": "ID:A", "target": "ID:B"}
    interactions = [dict(row)] if last_row else []
    interactions.append({**row, extra: {"evidence": ["preserve me"]} if extra == "resource_metadata" else "+"})
    payload = {"columns": ["source", "target"], "interactions": interactions}
    with pytest.raises(ValueError, match=rf"record {len(interactions)}.*{extra}"):
        read_table(json.dumps(payload).encode(), "json")


@pytest.mark.parametrize("columns", [["source", "target", "source"], "source,target", ["source", 3], None])
def test_json_rejects_invalid_column_declarations(columns):
    with pytest.raises(ValueError, match="columns"):
        read_table(json.dumps({"columns": columns, "interactions": []}).encode(), "json")


@pytest.mark.parametrize("record", [None, ["ID:A", "ID:B"], "row", 3])
def test_json_requires_object_records(record):
    with pytest.raises(ValueError, match="record 2.*object"):
        read_table(json.dumps({"interactions": [{"source": "ID:A", "target": "ID:B"}, record]}).encode(), "json")


@pytest.mark.parametrize("content", [
    b'{"interactions":[],"interactions":[{}]}',
    b'{"interactions":[{"source":"ID:A","source":"ID:C","target":"ID:B"}]}',
    b'{"interactions":[],"attributes":{"node_aliases":{"A":"ID:A","A":"ID:B"}}}',
    b'{"interactions":[{"source":"ID:A","target":"ID:B","resource_metadata":{"score":NaN}}]}',
])
def test_json_rejects_duplicate_keys_and_nonfinite_values(content):
    with pytest.raises(ValueError):
        read_table(content, "json")


@pytest.mark.parametrize("declared", [False, True])
def test_json_preserves_sparse_fields_large_integers_and_nested_evidence(declared):
    rows = [{"source": "ID:A", "target": "ID:B", "effect": "+", "references": 9007199254740993},
            {"source": "ID:B", "target": "ID:C", "effect": "+", "resource_metadata": {"evidence": ["α"]}}]
    columns = ["target", "source", "effect", "references", "resource_metadata"]
    payload = {"interactions": rows}
    if declared:
        payload["columns"] = columns
    table = read_table(json.dumps(payload).encode(), "json")
    assert isinstance(table.iloc[0]["references"], int)
    assert int(table.iloc[0]["references"]) == 9007199254740993
    assert table.iloc[1]["resource_metadata"] == {"evidence": ["α"]}
    if declared:
        assert list(table.columns) == columns


def test_json_accepts_empty_schema_bearing_table():
    table = read_table(b'{"columns":["source","target","is_stimulation"],"interactions":[]}', "json")
    assert table.empty
    assert list(table.columns) == ["source", "target", "is_stimulation"]


def test_snapshot_publication_is_exclusive(tmp_path):
    path = tmp_path / "universe.json"
    write_snapshot(path, b"original")
    with pytest.raises(FileExistsError):
        write_snapshot(path, b"replacement")
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_interrupted_snapshot_write_cleans_temporary_and_final_files(tmp_path, monkeypatch):
    original = universes.tempfile.NamedTemporaryFile

    class Interrupted:
        def __init__(self, **kwargs):
            self.stream = original(**kwargs)
            self.name = self.stream.name

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def write(self, content):
            self.stream.write(content[:3])
            self.stream.flush()
            raise OSError("Interrupted fixture write")

    monkeypatch.setattr(universes.tempfile, "NamedTemporaryFile", Interrupted)
    with pytest.raises(OSError, match="Interrupted"):
        write_snapshot(tmp_path / "universe.json", b"complete")
    assert list(tmp_path.iterdir()) == []
