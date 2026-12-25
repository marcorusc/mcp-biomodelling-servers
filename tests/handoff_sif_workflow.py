"""SIF-restored Boolean handoff chain over MCP, run in a fresh interpreter.

A network created from a SIF carries source ancestry, so every handoff result
holds a compact manifest. The MCP layer validates each result again against the
tool's output model, which is where 2.7.0 failed; calling the Python functions
directly does not reach that check.
"""

import asyncio
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import neko.core.network as library
import pandas as pd
from mcp import Client

if not hasattr(library.Network, "history_dict"):
    sys.exit(77)

from MaBoSS import server as boolean  # noqa: E402
from mcp_biomodelling_servers.handoff import load_handoff_manifest  # noqa: E402
from NeKo import server as neko  # noqa: E402
from PhysiCell import server as multicellular  # noqa: E402

SIF = "A\tactivation\tB\nB\tactivation\tC\nC\tinhibition\tA\n"


async def checked(client, name, **arguments):
    result = await client.call_tool(name, arguments)
    assert not result.is_error, (name, result.content)
    return result.structured_content


def assert_compact(manifest):
    ancestry = manifest["source_ancestry"]
    assert ancestry, "a SIF-created network must carry source ancestry"
    assert all(entry["evidence"]["blobs"] == {} for entry in ancestry)


async def chain(directory: Path, use_bundles: bool) -> None:
    sif = directory / "Network.sif"
    sif.write_text(SIF)
    async with Client(neko.mcp) as client:
        sid = neko.session_manager.create_session()
        await checked(client, "create_network", session_id=sid, list_of_initial_genes=[],
                      database="signor", sif_file=str(sif))
        exported = await checked(client, "export_neko_handoff", session_id=sid,
                                 biological_context="SIF fixture", output_nodes=["C"])
        assert_compact(exported["manifest"])
        neko_path = exported["manifest_file"]["path"]
        assert load_handoff_manifest(neko_path).source_ancestry[0].evidence.blobs
        source = {"manifest_path": neko_path}
        if use_bundles:
            source = {"handoff_bundle": await checked(
                client, "export_handoff_bundle", manifest_path=neko_path)}

    async with Client(boolean.mcp) as client:
        bsid = boolean.session_manager.create_session()
        imported = await checked(client, "import_neko_handoff", session_id=bsid, **source)
        assert_compact(imported["source_manifest"])
        await checked(client, "set_maboss_output_nodes", session_id=bsid, output_nodes=["C"])
        exported = await checked(client, "export_maboss_handoff", session_id=bsid,
                                 target_cell_type="tumour", include_result=False)
        assert_compact(exported["manifest"])
        maboss_path = exported["manifest_file"]["path"]
        source = {"manifest_path": maboss_path}
        if use_bundles:
            source = {"handoff_bundle": await checked(
                client, "export_handoff_bundle", manifest_path=maboss_path)}

    async with Client(multicellular.mcp) as client:
        psid = multicellular.session_manager.create_session()
        await checked(client, "create_simulation_domain", session_id=psid, domain_x=100, domain_y=100)
        await checked(client, "add_single_cell_type", session_id=psid, cell_type_name="tumour")
        attached = await checked(client, "import_maboss_handoff", session_id=psid, **source)
        assert_compact(attached["source_manifest"])
        assert_compact(attached["neko_manifest"])


def main() -> None:
    # Offline fixture: identifiers map to themselves and no database is fetched.
    library.mapping_node_identifier = lambda x: [
        None, x.removeprefix("ID:"), x if x.startswith("ID:") else "ID:" + x,
    ]
    library.check_gene_list_format = lambda _: True
    resources = pd.DataFrame(columns=[
        "source", "target", "is_directed", "is_stimulation", "is_inhibition",
        "form_complex", "references",
    ])
    neko.signor = lambda: SimpleNamespace(build=lambda: None, interactions=resources)
    for use_bundles in (False, True):
        with TemporaryDirectory() as directory:
            os.environ["MCP_BIOMODELLING_ARTIFACT_ROOT"] = directory
            asyncio.run(chain(Path(directory), use_bundles))
    print("SIF_HANDOFF_WORKFLOW_OK")


if __name__ == "__main__":
    main()
