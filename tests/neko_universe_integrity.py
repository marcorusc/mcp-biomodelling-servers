"""Extended offline checks called by the real-loader workflow in both modes."""

import copy
import csv
import hashlib
import io
import json
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from neko import inputs

from NeKo.session_manager import session_manager


async def check_integrity(directory, call, fail, reject_resource, sid):
    session = session_manager.get_session(sid)
    row = {"source": "ID:A", "target": "ID:B", "effect": "+", "references": "00123",
           "resource_metadata": {"provider": "fixture", "evidence": [{"detail": "α"}]}}
    attributes = {"node_labels": {"ID:A": "A", "ID:B": "B"},
                  "node_aliases": {"AliasA": "ID:A", "ID:B": "ID:B"}}

    def payload(**changes):
        return {"interactions": [copy.deepcopy(row)], "attributes": copy.deepcopy(attributes), **changes}

    def saved(summary):
        from pathlib import Path

        return json.loads(Path(summary["snapshot_file"]).read_text())

    async def prepare(data, **kwargs):
        return await call("create_universe", resource_text=json.dumps(data), resource_format="json", **kwargs)

    for fmt, delimiter in [("csv", ","), ("tsv", "\t")]:
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, delimiter=delimiter, lineterminator="\r\n")
        references = '雪,\t"quoted"\r\nsecond line ' + "x" * 150_000
        writer.writerow(["source", "target", "effect", "references", "optional"])
        writer.writerow(["00123", "NA", "+", references, ""])
        text = "\ufeff" + stream.getvalue()
        resource_file = directory / f"quoted.{fmt}"
        resource_file.write_text(text, encoding="utf-8", newline="")
        for source in [{"resource_text": text}, {"resource_file": str(resource_file)}]:
            universe = await call("create_universe", resource_format=fmt, **source)
            actual = saved(universe)["interactions"][0]
            assert (actual["source"], actual["target"]) == ("00123", "NA")
            assert actual["is_stimulation"] and not actual["is_inhibition"]
            assert actual["references"] == references and actual["optional"] == ""

    # Canonical and alternate seeds, filters and later node addition agree.
    for aliases in [{"AliasA": "ID:A", "ID:B": "ID:B"},
                    {"AliasA": "HopA", "HopA": "ID:A"}]:
        data = payload(attributes={**attributes, "node_aliases": aliases})
        for filters in [None, {"include_nodes": ["AliasA", "ID:B"]}]:
            universe = await prepare(data, filters=filters)
            for seeds in [["ID:A", "ID:B"], ["AliasA", "ID:B"]]:
                await call("create_network", list_of_initial_genes=seeds, universe_id=universe["universe_id"], max_len=1, consensus=False, verbosity="full")
                assert session.network.edges[["source", "target", "Effect"]].to_dict("records") == [
                    {"source": "ID:A", "target": "ID:B", "Effect": "stimulation"}]
                assert session.network.convert_edgelist_into_genesymbol()[["source", "target", "Effect"]].to_dict("records") == [
                    {"source": "A", "target": "B", "Effect": "stimulation"}]
            await call("create_network", list_of_initial_genes=["ID:B"], universe_id=universe["universe_id"], max_len=1, consensus=False)
            await call("add_nodes", genes=["AliasA"], autoconnect=True, consensus=False)
            assert session.network.edges.iloc[0]["source"] == "ID:A"
            restored = await call("create_universe", resource_file=universe["snapshot_file"], resource_format="json")
            assert saved(restored)["interactions"] == saved(universe)["interactions"]
            assert saved(restored)["attributes"]["node_aliases"] == saved(universe)["attributes"]["node_aliases"]
        excluded = await prepare(data, filters={"exclude_nodes": ["AliasA"]})
        assert excluded["interaction_count"] == 0
        assert saved(excluded)["attributes"]["node_aliases"] == {}
        await call("create_universe", resource_file=excluded["snapshot_file"], resource_format="json")

    for aliases, error in [({"AliasA": "Loop", "Loop": "AliasA"}, "cycle"),
                           ({"AliasA": "ID:removed"}, "canonical endpoint")]:
        await reject_resource(error, resource_text=json.dumps(payload(attributes={**attributes, "node_aliases": aliases})), resource_format="json")
    normalized_collision = payload(interactions=[row, {"source": "ID:A_s1", "target": "ID:A_S1", "effect": "+"}])
    await reject_resource("phosphosite", resource_text=json.dumps(normalized_collision), resource_format="json")
    normalized_alias = payload(interactions=[row, {"source": "B_S1", "target": "ID:B", "effect": "+"}],
                               attributes={"node_aliases": {"B_s1": "ID:A"}})
    await reject_resource("phosphosite", resource_text=json.dumps(normalized_alias), resource_format="json")

    # The same normalization applies to phosphosite filters and seeds.
    site = await prepare({"interactions": [{"source": "ID:A", "target": "B_S1", "effect": "+"}],
                          "attributes": {"node_labels": {"ID:A": "A", "B_S1": "B_S1"}}},
                         filters={"include_nodes": ["ID:A", "B_s1"]})
    await call("create_network", list_of_initial_genes=["ID:A", "B_s1"], universe_id=site["universe_id"], max_len=1, consensus=False)
    assert session.network.edges.iloc[0]["target"] == "B_S1"

    # Validate the combined identity space before aggregation in either order.
    first = pd.DataFrame([row])
    first.attrs = {"node_aliases": {"ID:C": "ID:A"}, "node_labels": {"ID:A": "A", "ID:B": "B"}}
    second = pd.DataFrame([{"source": "ID:C", "target": "ID:B", "effect": "-"}])
    for providers in [["signor", "omnipath"], ["omnipath", "signor"]]:
        for merge in [False, True]:
            with patch.object(inputs, "signor", return_value=SimpleNamespace(interactions=first)), patch.object(inputs, "omnipath", return_value=SimpleNamespace(interactions=second)):
                await reject_resource("node_aliases", sources=[{"provider": name} for name in providers], merge_effects=merge)

    # Different providers and repeated instances retain their reports and
    # opposing signed evidence in both merge modes, independently of order.
    positive = inputs.Universe(pd.DataFrame([row]))
    negative = inputs.Universe(pd.DataFrame([{**row, "effect": "-", "resource_metadata": {"provider": "other", "evidence": [{"detail": "β"}]}}]))
    positive.interactions.attrs["fixture"] = "positive"
    negative.interactions.attrs["fixture"] = "negative"
    for merge in [False, True]:
        for providers in [["signor", "omnipath"], ["omnipath", "signor"], ["signor", "signor"]]:
            with patch.object(inputs, "signor", side_effect=[positive, negative] if providers == ["signor", "signor"] else None, return_value=positive), patch.object(inputs, "omnipath", return_value=negative):
                universe = await call("create_universe", sources=[{"provider": name} for name in providers], merge_effects=merge)
            assert universe["conflicting_count"] == 1 and universe["interaction_count"] == (1 if merge else 2)
            if merge:
                await call("create_network", list_of_initial_genes=["A", "B"], universe_id=universe["universe_id"], max_len=1, consensus=False)
                assert session.network.edges.iloc[0]["Effect"] == "bimodal"
            else:
                assert "first-row" in universe["warnings"][-1]
            data = saved(universe)
            assert {report["fixture"] for report in data["attributes"]["resource_reports"]} == {"positive", "negative"}
            assert len(data["recipe"]["sources"]) == 2
            reimport = await call("create_universe", resource_file=universe["snapshot_file"], resource_format="json")
            assert saved(reimport)["interactions"] == data["interactions"]

    numeric = pd.DataFrame([{**row, "references": 9007199254740993}])
    missing = pd.DataFrame([{"source": "ID:B", "target": "ID:C", "effect": "+"}])
    for merge in [False, True]:
        for providers in [["signor", "omnipath"], ["omnipath", "signor"]]:
            with patch.object(inputs, "signor", return_value=SimpleNamespace(interactions=numeric)), patch.object(inputs, "omnipath", return_value=SimpleNamespace(interactions=missing)):
                universe = await call("create_universe", sources=[{"provider": name} for name in providers], merge_effects=merge)
            records = saved(universe)["interactions"]
            reference = next(record["references"] for record in records if record["source"] == "ID:A")
            assert reference == ("9007199254740993" if merge else 9007199254740993)
            if not merge:
                assert isinstance(reference, int)
            restored = await call("create_universe", resource_file=universe["snapshot_file"], resource_format="json")
            assert saved(restored)["interactions"] == records

    # Sparse numeric identifiers must never pass through float inference.
    sparse = payload(interactions=[{**row, "references": 9007199254740993},
                                   {"source": "ID:B", "target": "ID:C", "effect": "+", "resource_metadata": {"evidence": ["雪"]}}])
    for declared in [False, True]:
        data = copy.deepcopy(sparse)
        if declared:
            data["columns"] = ["source", "target", "effect", "references", "resource_metadata"]
        universe = await prepare(data)
        expected = saved(universe)
        assert expected["interactions"][0]["references"] == 9007199254740993
        assert isinstance(expected["interactions"][0]["references"], int)
        reimport = await call("create_universe", resource_file=universe["snapshot_file"], resource_format="json")
        assert saved(reimport)["interactions"] == expected["interactions"]
        await call("create_network", list_of_initial_genes=["AliasA", "ID:B"], universe_id=reimport["universe_id"], max_len=1, consensus=False)
        assert session.network.edges.iloc[0]["Effect"] == "stimulation"

    # Supplied server-owned identity attributes cannot masquerade as provenance.
    spoof = await prepare(payload(attributes={**attributes, "database_name": "old", "mcp_universe": {"universe_id": "forged"}}))
    assert "mcp_universe" not in saved(spoof)["attributes"]
    assert saved(spoof)["attributes"]["database_name"] == f"Universe {spoof['universe_id']}"

    # Verified reads must validate identity too, even with a matching digest.
    from pathlib import Path

    current = session.network
    history = copy.deepcopy(current.history_dict())
    snapshot = Path(spoof["snapshot_file"])
    original = snapshot.read_bytes()
    malicious = saved(spoof)
    malicious["attributes"]["node_aliases"] = {"ID:A": "ID:B"}
    content = json.dumps(malicious).encode()
    old_summary = session.universes[spoof["universe_id"]]
    session.universes[spoof["universe_id"]] = old_summary.model_copy(update={"sha256": hashlib.sha256(content).hexdigest()})
    snapshot.write_bytes(content)
    try:
        await fail("create_network", "node_aliases", list_of_initial_genes=["ID:A", "ID:B"], universe_id=spoof["universe_id"])
        await reject_resource("node_aliases", resource_file=str(snapshot), resource_format="json")
    finally:
        session.universes[spoof["universe_id"]] = old_summary
        snapshot.write_bytes(original)
    assert session.network is current and current.history_dict() == history
    snapshot.unlink()
    try:
        assert await call("inspect_universe", universe_id=spoof["universe_id"]) == spoof
        await fail("create_network", snapshot.name, list_of_initial_genes=["ID:A"], universe_id=spoof["universe_id"])
        assert session.network is current and current.history_dict() == history
    finally:
        snapshot.write_bytes(original)

    from NeKo.services import universes

    with patch.object(universes, "MAX_RESOURCE_BYTES", 512):
        await reject_resource("exceeds", resource_text=json.dumps(payload()), resource_format="json")
        oversized = directory / "oversized.json"
        oversized.write_bytes(b" " * 513)
        await reject_resource("limited", resource_file=str(oversized), resource_format="json")
    with patch.object(universes, "write_snapshot", side_effect=OSError("Interrupted fixture publication")):
        await reject_resource("Interrupted", resource_text=json.dumps(payload()), resource_format="json")
    with patch.object(inputs, "huri", side_effect=RuntimeError("Fixture provider failed")):
        await reject_resource("provider failed", sources=[{"provider": "huri"}])

    # NeKo's table-wide effect conversion discards flag-only rows. Reject
    # mixed columns before filtering/merging, through both MCP input routes.
    await reject_resource("Mixed sign representations", resource_text=json.dumps({"interactions": [
        {"source": "ID:A", "target": "ID:B", "effect": "+"},
        {"source": "ID:C", "target": "ID:B", "is_inhibition": True}]}), resource_format="json")
    await reject_resource("Mixed sign representations", resource_text=json.dumps({"interactions": [
        {"source": "ID:A", "target": "ID:B", "sign": "+"},
        {"source": "ID:C", "target": "ID:B", "inhibits": True}]}), resource_format="json",
                          column_mapping={"sign": "effect", "inhibits": "is_inhibition"})
    for flag in ["is_stimulation", "is_inhibition", "form_complex"]:
        mixed = [{"source": "ID:A", "target": "ID:B", "effect": "+"},
                 {"source": "ID:C", "target": "ID:B", flag: True}]
        for reverse in [False, True]:
            rows = list(reversed(mixed)) if reverse else mixed
            for fmt, delimiter in [("json", None), ("csv", ","), ("tsv", "\t")]:
                if fmt == "json":
                    text = json.dumps({"interactions": rows})
                else:
                    stream = io.StringIO(newline="")
                    writer = csv.DictWriter(stream, fieldnames=["source", "target", "effect", flag], delimiter=delimiter)
                    writer.writeheader()
                    writer.writerows(rows)
                    text = stream.getvalue()
                mixed_file = directory / f"mixed-signs.{fmt}"
                mixed_file.write_text(text)
                for source in [{"resource_text": text}, {"resource_file": str(mixed_file)}]:
                    for merge in [False, True]:
                        await reject_resource("Mixed sign representations", resource_format=fmt,
                                              merge_effects=merge, filters={"only_signed": True, "exclude_nodes": ["ID:C"]}, **source)
    for flags in [{"effect": "+", "is_stimulation": False, "is_inhibition": True},
                  {"effect": "+", "is_inhibition": None}]:
        await reject_resource("remove the effect column", resource_text=json.dumps({"interactions": [
            {"source": "ID:A", "target": "ID:B", **flags}]}), resource_format="json")

    # Either consistent representation keeps both signed edges and the
    # inhibitory network edge through signed filtering and snapshot reimport.
    for signs in [[{"effect": "+"}, {"effect": "-"}],
                  [{"is_stimulation": True}, {"is_inhibition": True}]]:
        data = {"interactions": [{"source": source, "target": "ID:B", **flags}
                                 for source, flags in zip(["ID:A", "ID:C"], signs, strict=True)]}
        universe = await prepare(data, filters={"only_signed": True})
        assert universe["interaction_count"] == 2 and universe["unsigned_count"] == 0
        reimport = await call("create_universe", resource_file=universe["snapshot_file"], resource_format="json", filters={"only_signed": True})
        assert saved(reimport)["interactions"] == saved(universe)["interactions"]
        await call("create_network", list_of_initial_genes=["ID:A", "ID:B", "ID:C"], universe_id=reimport["universe_id"], max_len=1, consensus=False, only_signed=True)
        assert {(edge["source"], edge["target"], edge["Effect"]) for edge in session.network.edges.to_dict("records")} == {
            ("ID:A", "ID:B", "stimulation"), ("ID:C", "ID:B", "inhibition")}

    # Separate provider tables are normalized independently by NeKo, so their
    # representations can differ without dropping the flag-only interaction.
    for reverse in [False, True]:
        providers = ["omnipath", "signor"] if reverse else ["signor", "omnipath"]
        for merge in [False, True]:
            with patch.object(inputs, "signor", return_value=SimpleNamespace(interactions=pd.DataFrame([
                {"source": "ID:A", "target": "ID:B", "effect": "+"}]))), patch.object(inputs, "omnipath", return_value=SimpleNamespace(interactions=pd.DataFrame([
                {"source": "ID:C", "target": "ID:B", "is_inhibition": True}]))):
                universe = await call("create_universe", sources=[{"provider": name} for name in providers], merge_effects=merge, filters={"only_signed": True})
            assert universe["interaction_count"] == 2 and universe["unsigned_count"] == 0
            assert next(edge for edge in saved(universe)["interactions"] if edge["source"] == "ID:C")["is_inhibition"]

    # Keep NeKo's textual false parsing and complex/bimodal behavior.
    for flags, expected in [
        ({"effect": "false"}, (False, True, False)),
        ({"effect": ""}, (False, False, False)),
        ({"effect": "bimodal"}, (True, True, False)),
        ({"effect": "form complex"}, (False, False, True)),
    ]:
        universe = await prepare({"interactions": [{"source": "ID:A", "target": "ID:B", **flags}]})
        actual = saved(universe)["interactions"][0]
        assert tuple(actual[key] for key in ["is_stimulation", "is_inhibition", "form_complex"]) == expected
    for value in [False, "false", "0", "", True, "true"]:
        expected = value in [True, "true"]
        universe = await prepare({"interactions": [{"source": "ID:A", "target": "ID:B", "effect": "+", "consensus_stimulation": value, "consensus_inhibition": False}]})
        actual = saved(universe)["interactions"][0]
        assert actual["consensus_stimulation"] is expected, actual
        from neko.core.tools import check_sign

        assert check_sign(pd.DataFrame([actual]), consensus=True) == ("stimulation" if expected else "undefined")


async def check_network_identity(call, sid):
    """Replacement, SIF, history and exported provenance keep resource identity."""
    import neko.core.network as library

    from NeKo import server

    session = session_manager.get_session(sid)
    for index, effect in enumerate(["+", "-"], 1):
        data = {"interactions": [{"source": "ID:A", "target": "ID:B", "effect": effect},
                                 {"source": "ID:B", "target": "ID:C", "effect": "+"}]}
        universe = await call("create_universe", resource_text=json.dumps(data), resource_format="json")
        await call("create_network", list_of_initial_genes=["A", "B"], universe_id=universe["universe_id"], max_len=1, consensus=False)
        before = await call("status")
        assert before["universe_id"] == universe["universe_id"]
        assert universe["sha256"] in before["database_name"]
        assert session.network.edges.iloc[0]["Effect"] == ("stimulation" if effect == "+" else "inhibition")
        await call("add_nodes", genes=["C"], autoconnect=False)
        await call("navigate_network_history", action="checkout", state_id=before["state_id"])
        after = await call("status")
        assert after["universe_id"] == before["universe_id"] and after["database_name"] == before["database_name"]
        handoff = await call("export_neko_handoff", biological_context="Synthetic Universe identity fixture", output_nodes=["B"], artifact_prefix=f"universe-{index}")
        from pathlib import Path

        manifest = json.loads(Path(handoff["manifest_file"]["path"]).read_bytes())
        provenance = json.loads(Path(manifest["curation_file"]["path"]).read_bytes())
        assert provenance["mcp"]["database_name"] == before["database_name"]
        assert provenance["history"]["database_name"] == before["database_name"]
        await call("create_network", list_of_initial_genes=[], universe_id=universe["universe_id"], sif_text="A\tstimulation\tB\n", consensus=False)
        imported = await call("status")
        assert imported["universe_id"] == universe["universe_id"]
        assert imported["database_name"] == before["database_name"]

    real_network = library.Network

    def offline_network(*args, **kwargs):
        assert kwargs["resources"] == "omnipath"
        frame = inputs.Universe(pd.DataFrame([{"source": "ID:A", "target": "ID:B", "effect": "+"}]), name="OmniPath").interactions
        return real_network(*args, **{**kwargs, "resources": frame})

    with patch.object(server, "Network", new=offline_network):
        await call("create_network", list_of_initial_genes=["A", "B"], max_len=1, consensus=False)
    final = await call("status")
    assert "universe_id" not in final and final["database_name"] == "OmniPath"
    assert session.network_universe_id is None
