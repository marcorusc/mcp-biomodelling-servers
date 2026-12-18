"""Offline integration checks against the released NeKo Universe and Network."""

import asyncio
import copy
import hashlib
import json
import os
import socket
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import neko.core.network as library
import pandas as pd
from mcp import Client
from neko import inputs

from NeKo import server
from NeKo.session_manager import session_manager


async def workflow(directory, mode):
    os.environ["MCP_BIOMODELLING_ARTIFACT_ROOT"] = str(directory)
    library.mapping_node_identifier = lambda x: [
        None, x.removeprefix("ID:"), x if x.startswith("ID:") else "ID:" + x,
    ]
    library.check_gene_list_format = lambda _: True
    sid = session_manager.create_session()
    table = {
        "interactions": [
            {"source": "ID:A", "target": "ID:B", "effect": "stimulation", "references": "123", "resource_metadata": {"provider": "fixture", "evidence": [{"detail": "preserve me"}]}},
            {"source": "ID:B", "target": "ID:C", "effect": "inhibition"},
            {"source": "ID:C", "target": "ID:D", "effect": "undefined"},
        ],
        "attributes": {"node_aliases": {"AliasA": "ID:A"}, "node_labels": {"ID:A": "A"}},
    }
    async with Client(server.mcp, mode=mode) as client:
        async def call(name, **kwargs):
            result = await client.call_tool(name, {"session_id": sid, **kwargs})
            assert not result.is_error, (name, result.content)
            return result.structured_content

        async def fail(name, message, **kwargs):
            result = await client.call_tool(name, {"session_id": sid, **kwargs})
            assert result.is_error, (name, result.content)
            assert message.lower() in str(result.content).lower(), result.content

        base = await call("create_universe", resource_text=json.dumps(table), resource_format="json")
        assert base["node_count"] == 4 and base["interaction_count"] == 3
        assert base["unsigned_count"] == 1 and base["conflicting_count"] == 0
        assert not session_manager.get_session(sid).network
        assert "interactions" not in base and "nodes" not in base
        assert len(json.dumps(base)) < 2000
        snapshot = Path(base["snapshot_file"])
        original = snapshot.read_bytes()
        assert hashlib.sha256(original).hexdigest() == base["sha256"]
        saved = json.loads(original)
        assert saved["attributes"]["node_aliases"]["AliasA"] == "ID:A"
        assert saved["interactions"][0]["resource_metadata"]["evidence"][0]["detail"] == "preserve me"
        assert await call("inspect_universe", universe_id=base["universe_id"]) == base

        signed = await call("create_universe", resource_file=str(snapshot), resource_format="json", filters={"only_signed": True})
        assert signed["interaction_count"] == 2 and signed["unsigned_count"] == 0
        assert snapshot.read_bytes() == original
        restored = await call("create_universe", resource_file=str(snapshot), resource_format="json")
        restored_data = json.loads(Path(restored["snapshot_file"]).read_text())
        assert restored_data["interactions"] == saved["interactions"]
        assert restored_data["attributes"]["node_aliases"] == saved["attributes"]["node_aliases"]

        await call("create_network", list_of_initial_genes=["A", "C"], universe_id=base["universe_id"], max_len=2, consensus=False)
        network = session_manager.get_session(sid).network
        assert {tuple(pair) for pair in network.edges[["source", "target"]].values} == {("ID:A", "ID:B"), ("ID:B", "ID:C")}
        state = await call("status")
        assert state["universe_id"] == base["universe_id"]
        assert base["sha256"] in state["database_name"]
        before = copy.deepcopy(network.history_dict())
        # Review regressions must fail without publishing a snapshot or changing
        # the existing network, its history, or the selected Universe.
        async def reject_resource(message, **kwargs):
            session = session_manager.get_session(sid)
            registered = dict(session.universes)
            files = {path: path.read_bytes() for path in directory.rglob("universes/*") if path.is_file()}
            active = session.network
            history = copy.deepcopy(active.history_dict())
            identity = session.network_universe_id
            await fail("create_universe", message, **kwargs)
            assert session.universes == registered
            assert {path: path.read_bytes() for path in directory.rglob("universes/*") if path.is_file()} == files
            assert session.network is active and active.history_dict() == history
            assert session.network_universe_id == identity
            assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == base["sha256"]

        ambiguous = {
            "interactions": [{"source": "ID:A", "target": "ID:B", "effect": "+"},
                             {"source": "ID:C", "target": "ID:B", "effect": "-"}],
            "attributes": {"node_labels": {"ID:A": "A", "ID:B": "B", "ID:C": "C"},
                           "node_aliases": {"ID:A": "ID:C"}},
        }
        for selected in [None, {"include_nodes": ["ID:A", "ID:B"]}, {"exclude_nodes": ["ID:C"]}]:
            await reject_resource("node_aliases", resource_text=json.dumps(ambiguous), resource_format="json", filters=selected)
        for fmt, delimiter in [("csv", ","), ("tsv", "\t")]:
            malformed = [
                (delimiter.join(["source", "target", "effect", "effect"]) + "\n" + delimiter.join(["ID:A", "ID:B", "+", "-"]), "unique"),
                (delimiter.join(["source", "source", "effect"]) + "\n" + delimiter.join(["ID:A", "ID:B", "+"]), "unique"),
            ]
            header = delimiter.join(["source", "target", "effect"]) + "\n"
            good = delimiter.join(["ID:A", "ID:B", "+"]) + "\n"
            for row in [["ID:A", "ID:B"], ["ID:A", "ID:B", "+", "-"]]:
                for prefix in ["", good]:
                    malformed.append((header + prefix + delimiter.join(row), "record"))
            malformed.append((header + delimiter.join(["ID:A", "ID:B", '"unterminated']), "record"))
            for index, (text, error) in enumerate(malformed):
                await reject_resource(error, resource_text=text, resource_format=fmt)
                invalid_file = directory / f"invalid-{index}.{fmt}"
                invalid_file.write_text(text)
                await reject_resource(error, resource_file=str(invalid_file), resource_format=fmt)
        for signed_only in [False, True]:
            await reject_resource("record 1", resource_text=json.dumps({"columns": ["source", "target"], "interactions": [{"source": "ID:A", "target": "ID:B", "effect": "+"}]}), resource_format="json", filters={"only_signed": signed_only})

        from tests.neko_universe_integrity import check_integrity

        await check_integrity(directory, call, fail, reject_resource, sid)
        # Restore the baseline for the remaining original workflow checks.
        await call("create_network", list_of_initial_genes=["A", "C"], universe_id=base["universe_id"], max_len=2, consensus=False)
        network = session_manager.get_session(sid).network
        before = copy.deepcopy(network.history_dict())

        await fail("create_network", "not both", list_of_initial_genes=["A"], database="signor", universe_id=base["universe_id"])
        await fail("create_network", "Unknown Universe", list_of_initial_genes=["A"], universe_id="missing")
        await fail("create_universe", "exactly one", resource_text="source\ttarget\nA\tB", sources=[{"provider": "signor"}])
        await fail("create_universe", "source and target", resource_text="x\ty\nA\tB")
        await fail("create_universe", "unrecognised", resource_text="source\ttarget\teffect\nA\tB\tguess")
        await fail("create_universe", "nonempty", resource_text="source\ttarget\n\tB")
        await fail("create_universe", "unique", resource_text="a\ttarget\tsource\nA\tB\tC", column_mapping={"a": "source"})
        await fail("create_universe", "Unknown", resource_text=json.dumps(table), resource_format="json", filters={"include_nodes": ["missing"]})
        assert network.history_dict() == before
        assert (await call("status"))["universe_id"] == base["universe_id"]

        # Same-session creation never replaces the network or its resource snapshot.
        reduced = await call("create_universe", resource_text=json.dumps(table), resource_format="json", filters={"include_nodes": ["AliasA", "ID:B"]})
        assert reduced["interaction_count"] == 1
        assert session_manager.get_session(sid).network is network
        snapshot.write_bytes(original + b" ")
        await fail("create_network", "digest changed", list_of_initial_genes=["A"], universe_id=base["universe_id"])
        assert session_manager.get_session(sid).network is network
        snapshot.write_bytes(original)

        # Import column-mapped TSVs and CSVs from files and inline content.
        custom = directory / "custom.tsv"
        custom.write_text("from\tto\tsign\nID:A\tID:B\t-\n")
        external = await call("create_universe", resource_file=str(custom), column_mapping={"from": "source", "to": "target", "sign": "effect"})
        assert external["interaction_count"] == 1
        custom.write_text("changed after import")
        await call("create_network", list_of_initial_genes=["A", "B"], universe_id=external["universe_id"], consensus=False)
        assert session_manager.get_session(sid).network.edges.iloc[0]["Effect"] == "inhibition"
        csv = await call("create_universe", resource_text="source,target,effect\nID:A,ID:B,+\n", resource_format="csv")
        assert csv["interaction_count"] == 1

        # The signed-only filter can yield an empty, still portable Universe.
        empty = await call("create_universe", resource_text="source\ttarget\nID:A\tID:B\n", filters={"only_signed": True})
        assert empty["interaction_count"] == 0
        empty_copy = await call("create_universe", resource_file=empty["snapshot_file"], resource_format="json")
        assert empty_copy["node_count"] == 0
        complex_formation = await call("create_universe", resource_text="source\ttarget\teffect\nID:A\tID:B\tform complex\n", filters={"only_signed": True})
        assert complex_formation["interaction_count"] == 1 and complex_formation["unsigned_count"] == 0

        # Delegated loaders and native evidence combination use real Universes.
        positive = inputs.Universe(pd.DataFrame([{"source": "ID:A", "target": "ID:B", "effect": "+", "resource_metadata": {"provider": "one"}}]))
        negative = inputs.Universe(pd.DataFrame([{"source": "ID:A", "target": "ID:B", "effect": "-", "resource_metadata": {"provider": "two"}}]))
        with patch.object(inputs, "signor", return_value=positive), patch.object(inputs, "omnipath", return_value=negative):
            mixed = await call("create_universe", sources=[{"provider": "signor"}, {"provider": "omnipath"}], merge_effects=True)
            assert mixed["conflicting_count"] == 1 and mixed["interaction_count"] == 1
            evidence = json.loads(Path(mixed["snapshot_file"]).read_text())["interactions"][0]["resource_metadata"]["evidence"]
            assert {e["provider"] for e in evidence} == {"one", "two"}
            unmerged = await call("create_universe", sources=[{"provider": "signor"}, {"provider": "omnipath"}])
            assert unmerged["conflicting_count"] == 1 and unmerged["interaction_count"] == 2
        conflicting_alias = inputs.Universe(pd.DataFrame([{"source": "ID:B", "target": "ID:C", "effect": "+"}]))
        positive.interactions.attrs["node_aliases"] = {"ambiguous": "ID:A"}
        conflicting_alias.interactions.attrs["node_aliases"] = {"ambiguous": "ID:B"}
        with patch.object(inputs, "signor", return_value=positive), patch.object(inputs, "omnipath", return_value=conflicting_alias):
            await fail("create_universe", "Conflicting resource aliases", sources=[{"provider": "signor"}, {"provider": "omnipath"}])

        # PSP's native adapter accepts local input and preserves explicit sites.
        ks, rs = directory / "kinases.tsv", directory / "sites.tsv"
        ks.write_text("KIN_ORGANISM\tSUB_ORGANISM\tGENE\tSUB_GENE\tSUB_MOD_RSD\nhuman\thuman\tA\tB\tS1\n")
        rs.write_text("ORGANISM\tGENE\tMOD_RSD\tON_FUNCTION\nhuman\tB\tS1-p\tactivity, induced\n")
        psp = await call("create_universe", sources=[{"provider": "psp", "kinase_substrate": str(ks), "regulatory_sites": str(rs)}])
        assert psp["interaction_count"] == 2
        assert "B_S1" in {r["target"] for r in json.loads(Path(psp["snapshot_file"]).read_text())["interactions"]}
        await call("create_network", list_of_initial_genes=["A", "B_S1", "B"], universe_id=psp["universe_id"], max_len=1, consensus=False)
        assert set(session_manager.get_session(sid).network.nodes["Genesymbol"]) == {"A", "B_S1", "B"}
        assert len(session_manager.get_session(sid).network.edges) == 2
        with patch.object(inputs, "phosphosignor", return_value=negative) as loader:
            await call("create_universe", sources=[{"provider": "phosphosignor", "representation": "phosphosite", "identifiers": "genesymbol"}])
            loader.assert_called_once_with(representation="phosphosite", identifiers="genesymbol")

        # Real PhosphoSIGNOR keeps modification and protein-effect signs distinct.
        rich = directory / "signor.tsv"
        pd.DataFrame([{
            "ENTITYA": "A", "IDA": "P00001", "TYPEA": "protein",
            "ENTITYB": "B", "IDB": "P00002", "TYPEB": "protein",
            "EFFECT": "down-regulates activity", "MECHANISM": "phosphorylation",
            "RESIDUE": "Ser1", "DIRECT": "t", "ANNOTATOR": "fixture",
            "PMID": "1", "SIGNOR_ID": "synthetic-evidence", "TAX_ID": "9606",
        }]).to_csv(rich, sep="\t", index=False)
        phospho = await call("create_universe", sources=[{"provider": "phosphosignor", "path": str(rich), "representation": "phosphosite", "identifiers": "genesymbol"}])
        records = json.loads(Path(phospho["snapshot_file"]).read_text())["interactions"]
        assert len(records) == 2
        assert {(r["source"], r["target"], r["is_stimulation"], r["is_inhibition"]) for r in records} == {
            ("A", "B_S1", True, False), ("B_S1", "B", False, True),
        }
        for record in records:
            metadata = record["resource_metadata"]
            assert all(e["record"]["SIGNOR_ID"] == "synthetic-evidence" for e in metadata.get("evidence", [metadata]))
        activity = await call("create_universe", sources=[{"provider": "phosphosignor", "path": str(rich)}])
        assert activity["interaction_count"] == 1
        from neko.inputs._db import signor as signor_adapter

        # A local SIGNOR TSV still needs dictionaries when normalization is on.
        # Supply deterministic dictionaries at their I/O boundary; retain the
        # global socket guard and never depend on a developer's warm cache.
        dictionaries = {
            "complexes": pd.DataFrame([{"SIGNOR ID": "SIGNOR-Cfixture", "COMPLEX NAME": "FixtureComplex", "LIST OF ENTITIES": "P00001,P00002"}]),
            "protein_families": pd.DataFrame([{"SIGNOR ID": "SIGNOR-PFfixture", "PROT. FAMILY NAME": "FixtureFamily", "LIST OF ENTITIES": "P00001,P00002"}]),
            "phenotypes": pd.DataFrame([{"SIGNOR ID": "SIGNOR-PHfixture", "PHENOTYPE NAME": "FixturePhenotype", "PHENOTYPE DESCRIPTION": "Offline fixture"}]),
            "stimuli": pd.DataFrame([{"SIGNOR ID": "SIGNOR-STfixture", "STIMULUS NAME": "FixtureStimulus"}]),
        }
        assert not signor_adapter._cache_dir().exists()
        with patch.object(signor_adapter, "_load_signor_entity_dictionaries", return_value=dictionaries) as dictionary_loader:
            signor = await call("create_universe", sources=[{"provider": "signor", "path": str(rich)}])
            dictionary_loader.assert_called_once_with()
        assert signor["interaction_count"] == 1
        assert json.loads(Path(signor["snapshot_file"]).read_text())["interactions"][0]["is_inhibition"]

        # Both adapters expose the native opt-out. Non-protein IDs stay raw
        # when false; default/true normalization still uses the dictionaries.
        grouped = pd.read_csv(rich, sep="\t", dtype=str)
        grouped.loc[0, ["IDA", "ENTITYA", "TYPEA"]] = ["SIGNOR-PFfixture", "FixtureFamily", "protein family"]
        grouped_file = directory / "signor-groups.tsv"
        grouped.to_csv(grouped_file, sep="\t", index=False)
        for provider in ["signor", "phosphosignor"]:
            with patch.object(signor_adapter, "_load_signor_entity_dictionaries", return_value=dictionaries) as dictionary_loader:
                normalized = await call("create_universe", sources=[{"provider": provider, "path": str(grouped_file), "normalize_entities": True}])
                dictionary_loader.assert_called_once_with()
            normalized_row = json.loads(Path(normalized["snapshot_file"]).read_text())["interactions"][0]
            assert normalized_row["source"] == "PROTEIN_FAMILY:FixtureFamily"
            assert normalized_row["target"] == "P00002" and normalized_row["is_inhibition"]
            with patch.object(signor_adapter, "_load_signor_entity_dictionaries", side_effect=AssertionError("Unexpected dictionary lookup")) as dictionary_loader:
                raw = await call("create_universe", sources=[{"provider": provider, "path": str(grouped_file), "normalize_entities": False}])
                dictionary_loader.assert_not_called()
            raw_snapshot = json.loads(Path(raw["snapshot_file"]).read_text())
            raw_row = raw_snapshot["interactions"][0]
            assert raw_row["source"] == "SIGNOR-PFfixture"
            assert raw_row["target"] == "P00002" and raw_row["is_inhibition"]
            assert raw_snapshot["recipe"]["sources"][0]["options"]["normalize_entities"] is False
        assert not signor_adapter._cache_dir().exists()
        combined = await call("create_universe", sources=[
            {"provider": "psp", "kinase_substrate": str(ks), "regulatory_sites": str(rs)},
            {"provider": "phosphosignor", "path": str(rich), "representation": "phosphosite", "identifiers": "genesymbol"},
        ], merge_effects=True)
        assert combined["interaction_count"] == 2 and combined["conflicting_count"] == 1

        # HuRI is undirected and generally unsigned; the native loader expands
        # reciprocal edges and the normal signed-only default excludes them.
        huri = inputs.Universe(pd.DataFrame([{"source": "ID:A", "target": "ID:B"}]), directed=False)
        with patch.object(inputs, "huri", return_value=huri):
            undirected = await call("create_universe", sources=[{"provider": "huri"}])
        assert undirected["interaction_count"] == 2 and undirected["unsigned_count"] == 2
        await call("create_network", list_of_initial_genes=["A", "B"], universe_id=undirected["universe_id"], max_len=1, consensus=False)
        assert session_manager.get_session(sid).network.edges.empty
        await call("create_network", list_of_initial_genes=["A", "B"], universe_id=undirected["universe_id"], max_len=1, only_signed=False, consensus=False)
        assert len(session_manager.get_session(sid).network.edges) == 2

        from tests.neko_universe_integrity import check_network_identity

        await check_network_identity(call, sid)

        large = await call("create_universe", resource_text="source\ttarget\teffect\n" + "".join(f"N{i}\tN{i + 1}\t+\n" for i in range(5000)))
        large_summary = await call("inspect_universe", universe_id=large["universe_id"])
        assert large_summary["node_count"] == 5001
        assert large_summary["interaction_count"] == 5000
        assert len(json.dumps(large_summary)) < 2000
        assert "interactions" not in large_summary and "nodes" not in large_summary

        other = session_manager.create_session()
        result = await client.call_tool("inspect_universe", {"session_id": other, "universe_id": base["universe_id"]})
        assert result.is_error
        result = await client.call_tool("create_network", {"session_id": other, "list_of_initial_genes": ["A"], "universe_id": base["universe_id"]})
        assert result.is_error and session_manager.get_session(other).network is None
        await call("reset_network")
        assert "universe_id" not in await call("status")
        assert (await call("inspect_universe", universe_id=base["universe_id"]))["sha256"] == base["sha256"]
        await call("clean_generated_files")
        assert snapshot.is_file()

        from tests.neko_universe_lifecycle import check_lifecycle

        await check_lifecycle(client, call)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="neko-universes-") as temporary:
        # Synthetic fixtures must never silently fall back to live providers.
        with patch.object(socket.socket, "connect", side_effect=AssertionError("Unexpected network access")):
            asyncio.run(workflow(Path(temporary), sys.argv[1]))
    print("NEKO_UNIVERSES_OK")
