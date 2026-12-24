import copy
import io
import json
import logging
import os
import sys
from contextvars import ContextVar
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from threading import Lock
from typing import Annotated, List, Optional

import anyio
import pandas as pd
from pydantic import Field

from mcp_biomodelling_servers import __version__
from mcp_biomodelling_servers.artifact_manager import (
    clean_artifacts,
    get_artifact_dir,
    list_artifact_sessions as _list_artifact_sessions_on_disk,
    list_artifacts,
    safe_artifact_path,
    write_session_meta,
)
from mcp_biomodelling_servers.versions import package_versions, versions_line
from mcp_biomodelling_servers.handoff import (
    HandoffNetwork,
    HandoffPackage,
    HandoffProvenance,
    NeKoHandoffExportResult,
    NeKoToMaBoSSHandoffManifest,
    bnet_node_names,
    compact_result_manifests,
    handoff_artifact,
    verify_handoff_artifact,
    write_handoff_manifest,
)
from mcp_biomodelling_servers.import_lineage import capture_import, write_source_export, write_source_import
from mcp_biomodelling_servers.inline_sources import (
    MAX_INLINE_SOURCE_CHARS,
    resolve_source_path,
)
from mcp_biomodelling_servers.structured_outputs import (
    ArtifactSessionSummary,
    NeKoArtifactCleanupResult,
    NeKoArtifactFileListResult,
    NeKoArtifactSessionListResult,
    NeKoNetworkExportResult,
    NeKoSessionListResult,
    NeKoSessionSummary,
    artifact_file_summary,
    structured_report,
)

from mcp_biomodelling_servers.ode_handoff import (
    NeKoBioMASSHandoffExportResult,
    write_ode_handoff,
)
from .services.ode_exporting import ode_network

from .services.path_reporting import path_identities, printed_paths
from .app import mcp, tool
from .contracts import (
    AtopoStrategy,
    BridgeMode,
    Database,
    DESTRUCTIVE_IDEMPOTENT_CLOSED as _DESTRUCTIVE_IDEMPOTENT_CLOSED,
    DESTRUCTIVE_NON_IDEMPOTENT_CLOSED as _DESTRUCTIVE_NON_IDEMPOTENT_CLOSED,
    DESTRUCTIVE_NON_IDEMPOTENT_OPEN as _DESTRUCTIVE_NON_IDEMPOTENT_OPEN,
    GlobalStrategy,
    HandoffArtifactPrefix,
    IDEMPOTENT_CLOSED as _IDEMPOTENT_CLOSED,
    NON_IDEMPOTENT_CLOSED as _NON_IDEMPOTENT_CLOSED,
    NON_IDEMPOTENT_OPEN as _NON_IDEMPOTENT_OPEN,
    NonEmptyString,
    NonEmptyStringList,
    NormalizedConnectorMethod,
    NormalizedExportFormat,
    NormalizedInteractionNodeScope,
    NormalizedVerbosity,
    OutputFormat,
    PathPolicy,
    RadialDirection,
    READ_ONLY_CLOSED as _READ_ONLY_CLOSED,
    READ_ONLY_OPEN as _READ_ONLY_OPEN,
    ReusePolicy,
    TargetStrategy,
)
from .guidance import NEKO_AGENT_MANUAL, NEKO_SERVER_INSTRUCTIONS
from .services.exporting import export_sanitized_bnet
from .services.nekomata_imports import DeferredAttribute
from .services.universes import universe_resources
from .services.provenance import export_provenance, export_history
from .services.network_analysis import (
    edge_degrees as _edge_degrees,
    interaction_records as _interaction_records,
    node_records as _node_records,
    optional_text as _optional_text,
    partition_gene_set_edges as _partition_gene_set_edges,
    reference_list as _reference_list,
    referenced_interaction_records as _referenced_interaction_records,
    required_text as _required_text,
    resolve_requested_genes as _resolve_requested_genes,
)
from .session_manager import (
    DEFAULT_VERBOSITY,
    ensure_session,
    normalize_verbosity,
    session_manager,
)
from .src.helpers import (
    E_NO_NET,
    SUMMARY_HINT,
    _SERVER_ROOT,
    _export_dir,
    _get_translators,
    _invalidate,
    _session_network,
    _short_table,
    requires_network,
    sanitize_bnet_file,
    session_locked,
)
from .src.structured_outputs import (
    NeKoConnectionPreviewResult,
    NeKoConnectorSimulation,
    NeKoHubCandidate,
    NeKoInteractionFilterResult,
    NeKoNetworkInventoryResult,
    NeKoNetworkStatusResult,
    NeKoPathSearchResult,
    NeKoReferenceQueryResult,
)
from .tools.analysis import analyze_connectivity, analyze_gene_set
from .tools.curation import edit_interactions
from .tools.handoff_bundle import export_handoff_bundle  # noqa: F401
from .tools.universes import create_universe, inspect_universe
from .tools.guidance import (
    neko_agent_manual_resource,
    neko_workflow_prompt,
)
from .tools.history import (
    compare_network_states,
    list_network_history,
    navigate_network_history,
    network_history_resource,
    set_network_history_limit,
)
from .utils import (
    clean_for_markdown,
    format_connectivity_guidance,
    format_empty_network_response,
    format_network_creation_error,
    format_no_input_guidance,
    format_no_network_guidance,
    format_unsupported_format_guidance,
)

from mcp.server.mcpserver import Context
from mcp.types import CallToolResult

logger = logging.getLogger(__name__)
_stdout_capture_lock = Lock()
_path_output: ContextVar[io.StringIO | None] = ContextVar("neko_path_output", default=None)


class _ContextRoutedStdout:
    """Send this call's prints to its buffer and every other thread's to stdout.

    nekomata prints paths instead of returning them. Swapping ``sys.stdout``
    for a plain buffer would also capture whatever other tools print meanwhile.
    """

    def __init__(self, fallback):
        self._fallback = fallback

    def write(self, text):
        target = _path_output.get()
        return (target if target is not None else self._fallback).write(text)

    def flush(self):
        target = _path_output.get()
        (target if target is not None else self._fallback).flush()

    def __getattr__(self, name):
        return getattr(self._fallback, name)

# Imported on first use: importing nekomata contacts OmniPath (see the module).
Exports = DeferredAttribute("neko._outputs.exports", "Exports")
Network = DeferredAttribute("neko.core.network", "Network")
is_connected = DeferredAttribute("neko.core.tools", "is_connected")
signor = DeferredAttribute("neko.inputs", "signor")

# Compatibility facade for callers and tests that imported handlers directly
# from NeKo.server before registration was split into focused modules.
__all__ = [
    "NEKO_AGENT_MANUAL",
    "NEKO_SERVER_INSTRUCTIONS",
    "analyze_connectivity",
    "analyze_gene_set",
    "compare_network_states",
    "create_universe",
    "edit_interactions",
    "inspect_universe",
    "list_network_history",
    "mcp",
    "navigate_network_history",
    "neko_agent_manual_resource",
    "neko_workflow_prompt",
    "network_history_resource",
    "set_network_history_limit",
]

def _export_sanitized_bnet(
    network,
    destination: Path,
    *,
    overwrite: bool,
) -> dict:
    """Export through the service while retaining injectable test adapters."""
    return export_sanitized_bnet(
        network,
        destination,
        overwrite=overwrite,
        export_factory=Exports,
        sanitizer=sanitize_bnet_file,
    )


def _neko_package_version() -> str:
    """Return the installed NeKo distribution version for provenance."""
    try:
        return package_version("nekomata")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "Cannot export a handoff because the installed `nekomata` "
            "package version is unavailable."
        ) from exc


def _network_history_state_id(network) -> int | None:
    """Return a valid non-negative NeKo history state identifier when present."""
    value = getattr(network, "current_state_id", None)
    if value is None or isinstance(value, bool):
        return None
    try:
        state_id = int(value)
    except (TypeError, ValueError):
        return None
    return state_id if state_id >= 0 else None


@tool(
    title="Create signalling network",
    annotations=_DESTRUCTIVE_NON_IDEMPOTENT_OPEN,
    structured_output=True,
)
async def create_network(
                   list_of_initial_genes: Annotated[List[NonEmptyString], Field(description="Gene symbols to seed the network (e.g. ['TP53', 'MYC', 'CASP3']). Can be empty if sif_file or sif_text is provided.")],
                   ctx: Context,
                   database: Optional[Database] = Field(None, description="Knowledge-base shortcut: 'omnipath' or 'signor'. Omitting both database and universe_id uses OmniPath. Mutually exclusive with universe_id."),
                   sif_file: Optional[NonEmptyString] = Field(None, description="Absolute path to an existing SIF file to bootstrap the network from. Combined with list_of_initial_genes when both are given."),
                   max_len: int = Field(2, ge=1, le=4, description="Maximum seed-connection path length (1-4 edges). For longer searches, use apply_global_connection with an explicit max_len; see the manual's seed-only recipe."),
                   path_policy: PathPolicy = Field("one_shortest", description="Path selection for complete_connection: 'one_shortest' (compact), 'all_shortest' (all equal shortest alternatives), or 'all_bounded' (all paths through max_len)."),
                   reuse_policy: ReusePolicy = Field("discovered_paths", description="Topology reuse during complete_connection: 'none', 'discovered_paths', or 'induced_subgraph'."),
                   only_signed: bool = Field(True, description="Restrict to signed (+/-) interactions only. Set False to allow unsigned interactions when network is sparse."),
                   consensus: bool = Field(True, description="Use resource-specific consensus sign flags; this does not universally imply multiple databases or greater confidence."),
                   session_id: Optional[NonEmptyString] = Field(None, description="Session ID to write the network into. Omit to use the active/default session."),
                   verbosity: NormalizedVerbosity = Field(DEFAULT_VERBOSITY, description="Output detail level: 'summary' (default, token-frugal), 'preview' (truncated tables), 'full'."),
                   parent_manifest: Annotated[NonEmptyString | None, Field(description="Path to a verified source-lineage sidecar or supported typed parent manifest; records provenance, not approval.")] = None,
                   derived_from: Annotated[NonEmptyString | None, Field(description="Exact original artifact path recorded by parent_manifest, required for an edited derivative.")] = None,
                   sif_text: Annotated[str | None, Field(min_length=1, max_length=MAX_INLINE_SOURCE_CHARS, pattern=r"\S", description="Complete SIF file content, for callers whose files this server cannot read. Use instead of sif_file; it is stored verbatim in the session artifact directory.")] = None,
                   universe_id: Annotated[NonEmptyString | None, Field(description="Prepared Universe in this session. Use instead of database; later connection tools mine this fixed resource snapshot.")] = None) -> str:
    """Build a NeKo gene regulatory network from seed genes and/or a SIF file.

    Seed construction calls complete_connection to bridge genes via the database.
    Supply universe_id to mine a prepared Universe, or database for a shortcut.
    SIF import preserves the imported edges, adds requested genes separately,
    and does not run connection completion.
    Phosphosite seeds (e.g. SHC1_Y427) are distinct from parent proteins (SHC1).
    Build seed paths before adding parents with add_nodes(autoconnect=True);
    including parents as seeds changes the path search. See the phosphosite
    recipe in docs://neko/agent_manual.
    After creation, resolve bimodal interactions (edit_interactions set_effect with
    evidence, or remove_bimodal_interactions) and run analyze_connectivity()
    before exporting. Always call create_session() first.

    For SIF provenance, parent_manifest names a verified source-lineage sidecar.
    Byte-identical imports need no further argument; edited copies must also
    name the original artifact path as derived_from. Neither implies approval.
    """
    verbosity = normalize_verbosity(verbosity)
    if universe_id is not None and database is not None:
        raise ValueError("Supply universe_id or database, not both.")
    if universe_id is not None:
        session_id = ensure_session(session_id).session_id
    database = database or "omnipath"
    if database not in ["omnipath", "signor"]:
        raise ValueError("Unsupported database. Use `omnipath` or `signor`.")
    if sif_text is not None:
        session_id = ensure_session(session_id).session_id
        sif_file = resolve_source_path(
            sif_file, sif_text, artifact_dir=get_artifact_dir(_SERVER_ROOT, session_id),
            suffix=".sif", path_name="sif_file", text_name="sif_text",
        )
    if sif_file is not None and not os.path.isfile(sif_file):
        raise FileNotFoundError(
            f"SIF file not found: {sif_file}. If it exists on the caller's side, this "
            "server cannot read it (separate sandbox): pass its content as sif_text."
        )
    if sif_file is None and not list_of_initial_genes:
        raise ValueError(format_no_input_guidance())

    if sif_file is None and (parent_manifest is not None or derived_from is not None):
        raise ValueError("Import lineage requires sif_file.")
    # Validate provenance before resource loading or model construction.
    source_import = None
    if sif_file is not None:
        session_id = ensure_session(session_id).session_id
        source_import = await anyio.to_thread.run_sync(
            lambda: capture_import(sif_file, server="NeKo",
                                   session_id=session_id,
                                   parent_manifest=parent_manifest, derived_from=derived_from)
        )

    await ctx.report_progress(0, 4)

    def load_resources():
        if universe_id is not None:
            with session_manager.session_scope(session_id) as sess:
                try:
                    summary = sess.universes[universe_id]
                except KeyError as exc:
                    raise ValueError("Unknown Universe in this session. Call create_universe first.") from exc
                return universe_resources(summary)
        if database == "signor":
            logger.info("Downloading SIGNOR database")
            signor_res = signor()
            signor_res.build()
            logger.info("SIGNOR database downloaded successfully")
            return signor_res.interactions
        return "omnipath"

    resources = await anyio.to_thread.run_sync(load_resources)
    database_name = (
        resources.attrs["database_name"] if universe_id is not None
        else database.upper() if database == "signor" else "OmniPath"
    )
    await ctx.report_progress(1, 4)

    def build_network_locked() -> str:
        with session_manager.session_scope(session_id):
            sess = ensure_session(session_id)
            logger.info(
                "Creating NeKo network (session=%s) with genes=%s sif=%s",
                sess.session_id,
                list_of_initial_genes,
                sif_file,
            )

            # Build locally so a failed rebuild cannot replace a valid network.
            if sif_file is not None:
                try:
                    new_network = Network(
                        sif_file=sif_file,
                        resources=resources,
                        **({"database_name": database_name}
                           if hasattr(Network, "history_dict") else {}),
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"Unable to create network from SIF file: {e}"
                    ) from e

                imported_counts = (len(new_network.nodes), len(new_network.edges))
                failed_genes = []
                for gene in list_of_initial_genes:
                    try:
                        if new_network.add_node(gene) is False:
                            failed_genes.append(f"{gene}: rejected by the resource database")
                    except Exception as e:
                        failed_genes.append(f"{gene}: {e}")
                if failed_genes:
                    raise RuntimeError(
                        "Network loaded from the SIF file, but these genes "
                        f"could not be added: {'; '.join(failed_genes)}"
                    )
            else:
                new_network = Network(
                    list_of_initial_genes,
                    resources=resources,
                    **({"database_name": database_name}
                       if hasattr(Network, "history_dict") else {}),
                )
                logger.info(
                    "Running complete_connection (max_len=%s, "
                    "path_policy=%s, reuse_policy=%s, only_signed=%s)",
                    max_len,
                    path_policy,
                    reuse_policy,
                    only_signed,
                )
                new_network.complete_connection(
                    maxlen=max_len,
                    path_policy=path_policy,
                    reuse_policy=reuse_policy,
                    only_signed=only_signed,
                    consensus=consensus,
                )

            history_max_states = sess.get_history_max_states()
            if history_max_states is not None:
                new_network.set_max_history(history_max_states)

            try:
                df_edges = new_network.convert_edgelist_into_genesymbol()
            except Exception as e:
                raise RuntimeError(
                    format_network_creation_error(
                        "build_failed",
                        list_of_initial_genes,
                        str(e),
                    )
                ) from e
            if df_edges is None:
                raise RuntimeError(
                    format_network_creation_error(
                        "build_failed",
                        list_of_initial_genes,
                        "NeKo could not convert the network edge table.",
                    )
                )

            if source_import is not None:
                verify_handoff_artifact(source_import.source)
                write_source_import(
                    get_artifact_dir(_SERVER_ROOT, sess.session_id), source_import,
                )

            # Publish only after construction and validation have succeeded.
            sess.set_network(new_network, edges_df=df_edges)
            sess.network_universe_id = universe_id
            sess.source_import = source_import
            if source_import is not None:
                sess.import_history.append(source_import)

            operation_summary = (
                f"SIF imported: nodes={imported_counts[0]} edges={imported_counts[1]}; "
                f"explicit nodes added={len(new_network.nodes) - imported_counts[0]}; "
                "connection completion not performed. "
                if sif_file is not None else "Seed construction with connection completion. "
            )
            if df_edges.empty:
                logger.warning(
                    "No interactions found in the network; "
                    "check the input parameters"
                )
                return operation_summary + format_empty_network_response(
                    list_of_initial_genes,
                    database_name,
                    max_len,
                    only_signed,
                )

            num_edges = len(df_edges)
            num_nodes = len(new_network.nodes)
            logger.info(
                "Network created successfully: %s nodes, %s edges",
                num_nodes,
                num_edges,
            )

            if verbosity == "summary":
                return (
                    operation_summary + f"Network created: session={sess.session_id} "
                    f"nodes={num_nodes} edges={num_edges}. "
                    "Check connectivity via "
                    f"analyze_connectivity(). {SUMMARY_HINT}"
                )

            preview_df = df_edges[
                [
                    column
                    for column in ["source", "target", "Effect"]
                    if column in df_edges.columns
                ]
            ].head(100)
            preview_md = clean_for_markdown(preview_df).to_markdown(
                index=False,
                tablefmt="plain",
            )
            lines = [
                operation_summary,
                f"Network created (session={sess.session_id})",
                f"Initial genes: {', '.join(list_of_initial_genes)}",
                f"Nodes: {num_nodes} | Edges: {num_edges}",
            ]
            if verbosity == "preview":
                lines.append("Preview (first 100):\n" + preview_md)
            elif verbosity == "full":
                lines.append(
                    "Full preview (first 100 interactions):\n" + preview_md
                )
                lines.append(
                    f"Parameters: database={database_name} max_len={max_len} "
                    f"path_policy={path_policy} reuse_policy={reuse_policy} "
                    f"only_signed={only_signed} "
                    f"consensus={consensus}"
                )
            return "\n".join(lines)

    response = await anyio.to_thread.run_sync(build_network_locked)
    await ctx.report_progress(4, 4)
    return response

@tool(
    title="Add genes",
    annotations=_NON_IDEMPOTENT_OPEN,
    structured_output=True,
)
@requires_network
def add_nodes(
        genes: Annotated[NonEmptyStringList, Field(description="Gene or phosphosite identifiers to add (e.g. ['TP53'] or ['SHC1_Y427']).")],
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to use the active/default session."),
        autoconnect: bool = Field(True, description="Add resource-backed direct edges among current network nodes, including new nodes. No multi-step search; may add edges beyond the intended new-node connections. False adds nodes only."),
        only_signed: Optional[bool] = Field(None, description="Override the session default and keep only signed autoconnect edges."),
        consensus: Optional[bool] = Field(None, description="Override the session default and require consensus-supported autoconnect edges."),
        sess=None, network=None) -> str:
    """Add one or more gene nodes to the current network in a single call.

    autoconnect uses direct-neighbour lookup only (equivalent to maxlen=1),
    which is far cheaper than complete_connection. For multi-step bridging use
    connect_targeted_nodes() or apply_global_connection() after adding nodes.
    For terminal phosphosite effects, add parent proteins after path construction
    with autoconnect=True and matching only_signed/consensus settings. Inspect
    the result: autoconnect may also add other resource-backed direct edges.
    """
    added = 0
    unchanged = 0
    failed_genes = []
    for gene in genes:
        try:
            before_count = len(network.nodes)
            accepted = network.add_node(gene)
            if accepted is False:
                failed_genes.append(f"{gene}: rejected by the resource database")
            elif len(network.nodes) > before_count:
                added += len(network.nodes) - before_count
            else:
                unchanged += 1
        except Exception as e:
            failed_genes.append(f"{gene}: {e}")
    if failed_genes:
        _invalidate(sess)
        raise RuntimeError(
            f"Added {added}/{len(genes)} genes, but these additions failed: "
            f"{'; '.join(failed_genes)}"
        )

    if autoconnect:
        params = sess.get_completion_params()
        osgn = only_signed if only_signed is not None else params.get('only_signed', True)
        cons = consensus if consensus is not None else params.get('consensus', True)
        try:
            network.connect_nodes(only_signed=osgn, consensus_only=cons)
        except Exception as e:
            _invalidate(sess)
            raise RuntimeError(
                f"Added {added}/{len(genes)} genes, but autoconnect failed: {e}"
            ) from e

    _invalidate(sess)
    autoconnect_note = (
        "Autoconnected direct neighbours." if autoconnect else "No autoconnect."
    )
    return (
        f"Added {added}/{len(genes)} genes. Unchanged: {unchanged}. "
        f"{autoconnect_note} {SUMMARY_HINT}"
    )

@tool(
    title="Remove gene",
    annotations=_DESTRUCTIVE_NON_IDEMPOTENT_CLOSED,
    structured_output=True,
)
@requires_network
def remove_gene(
        gene: Annotated[NonEmptyString, Field(description="Gene symbol to remove. Case-insensitive; closest match is suggested if not found.")],
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to use the active/default session."),
        sess=None, network=None) -> str:
    """Remove a gene node (and all its edges) from the current network.

    Use list_genes_and_interactions() first to verify the exact symbol present in the network.
    """
    try:
        df_nodes = network.nodes if hasattr(network, 'nodes') else None
        if df_nodes is None:
            raise RuntimeError("Network node table unavailable.")

        # Collect possible identifiers (Genesymbol + Uniprot) for lookup (case-insensitive)
        symbols = set()
        symbol_map = {}  # lower -> original
        if 'Genesymbol' in df_nodes.columns:
            for val in df_nodes['Genesymbol'].dropna().astype(str):
                lv = val.upper()
                symbols.add(lv)
                symbol_map[lv] = val
        if 'Uniprot' in df_nodes.columns:
            for val in df_nodes['Uniprot'].dropna().astype(str):
                lv = val.upper()
                if lv not in symbol_map:
                    symbol_map[lv] = val  # prefer Genesymbol if duplicate
                symbols.add(lv)

        query = gene.upper()
        if query not in symbols:
            # Suggest similar (substring or Levenshtein-lite via length difference) - keep it lightweight
            candidates = list(symbol_map.values())
            partial = [c for c in candidates if query in c.upper() or c.upper() in query]
            # If no substring hits, fall back to first few for orientation
            suggestions = partial[:5] if partial else candidates[:5]
            msg = f"**Gene not found:** {gene} is not present in this session's network."
            if suggestions:
                msg += f"\n**Closest / sample nodes:** {', '.join(suggestions)}"
            msg += "\n**Tip:** Use list_genes_and_interactions(verbosity='preview') to inspect current nodes/interactions."
            raise ValueError(msg)

        # Use original casing for removal if stored
        original_name = symbol_map.get(query, gene)
        network.remove_node(original_name)
        _invalidate(sess)
        return f"Gene removed: {original_name}."
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Error removing gene {gene}: {e}") from e

@tool(
    title="Remove interaction",
    annotations=_DESTRUCTIVE_NON_IDEMPOTENT_CLOSED,
    structured_output=True,
)
@requires_network
def remove_interaction(
        node_A: Annotated[NonEmptyString, Field(description="Source gene symbol (interaction goes A -> B).")],
        node_B: Annotated[NonEmptyString, Field(description="Target gene symbol (interaction goes A -> B).")],
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to use the active/default session."),
        sess=None, network=None) -> str:
    """Remove a directed edge A -> B from the network (does not affect B -> A if it exists).

    Use filter_interactions() or list_genes_and_interactions() to locate the exact edge first.
    """
    try:
        df_edges = network.convert_edgelist_into_genesymbol()
    except Exception as e:
        raise RuntimeError(f"Unable to retrieve network edges: {e}") from e
    if df_edges.empty:
        raise ValueError(
            "No interactions exist in the network. "
            "Use list_genes_and_interactions() to inspect it first."
        )
    # Check if the interaction exists in the specified direction
    mask = (df_edges['source'] == node_A) & (df_edges['target'] == node_B)
    if not df_edges[mask].empty:
        try:
            network.remove_edge(node_A, node_B)
            _invalidate(sess)
            return f"Interaction removed: {node_A}->{node_B}."
        except Exception as e:
            raise RuntimeError(
                f"Error removing interaction {node_A} -> {node_B}: {e}"
            ) from e
    else:
        raise ValueError(
            f"Interaction not found: no interaction from {node_A} to {node_B} "
            "in the current network.\n"
            "**Tip:** Use list_genes_and_interactions() to inspect available "
            "interactions."
        )

# TO DO: Implement export of images with graphviz

# TO DO: implement GO enrichment

@tool(
    title="Export network",
    annotations=_NON_IDEMPOTENT_CLOSED,
    structured_output=True,
)
@session_locked
def export_network(
        format: NormalizedExportFormat = Field("sif", description="sif, bnet (connected network without bimodal interactions), or history (all retained snapshots and explanations)."),
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to use the active/default session."),
        verbosity: NormalizedVerbosity = Field(DEFAULT_VERBOSITY, description="Output detail level: 'summary', 'preview', or 'full'.")) -> Annotated[CallToolResult, NeKoNetworkExportResult]:
    """Export the current network to SIF or BNET format.

    After BNET export, hand the file path to the MaBoSS server via bnet_to_bnd_and_cfg().
    BNET export fails if the network is not fully connected — run analyze_connectivity() first —
    or if bimodal interactions remain: resolve them with edit_interactions or remove_bimodal_interactions.
    """
    verbosity = normalize_verbosity(verbosity)
    export_format = format.lower()
    if export_format not in {"sif", "bnet", "history"}:
        raise ValueError(format_unsupported_format_guidance(format))

    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(format_no_network_guidance())
    out_dir = _export_dir(sess.session_id)

    if export_format == "history":
        path = export_history(network, sess, out_dir)
        return structured_report(f"History exported: {path}", NeKoNetworkExportResult(
            server="NeKo", session_id=sess.session_id, format="history",
            file=artifact_file_summary(path, session_id=sess.session_id),
            renamed_nodes=[], duplicate_rules_removed=[],
        ))

    # ── SIF export ────────────────────────────────────────────────────────────
    if export_format == "sif":
        out_path = str(out_dir / "Network.sif")
        try:
            Exports(network).export_sif(out_path)
        except Exception as e:
            raise RuntimeError(f"Error exporting SIF: {e}") from e
        if verbosity == "summary":
            text = f"SIF exported: {out_path}. {SUMMARY_HINT}"
        else:
            try:
                df_prev = pd.read_csv(out_path, sep="\t", header=None,
                                      names=["source", "interaction", "target"],
                                      nrows=100, dtype=str).dropna(how="all")
                preview_md = _short_table(df_prev, max_rows=100)[0]
            except Exception:
                preview_md = "_Preview unavailable._"
            text = (
                f"SIF exported: `{out_path}`\n\n"
                f"Preview (first 100 rows):\n{preview_md}"
            )
        curation = export_provenance(network, sess, handoff_artifact(
            out_path, server="NeKo", session_id=sess.session_id, role="neko_sif"))
        write_source_export(out_path, server="NeKo", session_id=sess.session_id,
                            imports=[sess.source_import] if sess.source_import else [], curation_file=curation)
        payload = NeKoNetworkExportResult(
            server="NeKo",
            session_id=sess.session_id,
            format="sif",
            curation_file=curation,
            file=artifact_file_summary(
                out_path,
                session_id=sess.session_id,
            ),
            renamed_nodes=[],
            duplicate_rules_removed=[],
        )
        return structured_report(text, payload)

    # ── BNET export ───────────────────────────────────────────────────────────
    else:
        if not is_connected(network):
            raise RuntimeError(format_connectivity_guidance())
        output_path = safe_artifact_path(out_dir, "Network.bnet")
        result = _export_sanitized_bnet(
            network,
            output_path,
            overwrite=True,
        )
        out_path = str(output_path)

        if verbosity == "summary":
            text = f"BNET exported: {out_path}. {SUMMARY_HINT}"
        else:
            try:
                df_prev = pd.read_csv(out_path, sep=",", header=None,
                                      names=["gene", "expression"],
                                      nrows=100, dtype=str).dropna(how="all")
                preview_md = _short_table(df_prev, max_rows=100)[0]
            except Exception:
                preview_md = "_Preview unavailable._"

            md_lines = [
                f"BNET exported: `{out_path}`",
                f"Next: call `bnet_to_bnd_and_cfg('{out_path}')` in the MaBoSS server.",
                "",
                "Preview (first 100 rows):",
                preview_md,
            ]
            if result["cleaned_names"]:
                md_lines.append(f"\n**Note:** Renamed to remove special characters: "
                                f"{', '.join(sorted(result['cleaned_names']))}")
            if result["duplicates_removed"]:
                md_lines.append(f"\n**Note:** Removed duplicate rules for (isoforms collapsed to first): "
                                f"{', '.join(sorted(set(result['duplicates_removed'])))}")
            text = "\n".join(md_lines)
        curation = export_provenance(network, sess, handoff_artifact(
            out_path, server="NeKo", session_id=sess.session_id, role="neko_bnet"),
            node_renames=result.get("name_mapping"), projection=result.get("library_projection"),
            history_payload=result.get("library_history"))
        write_source_export(out_path, server="NeKo", session_id=sess.session_id,
                            imports=[sess.source_import] if sess.source_import else [], curation_file=curation)
        payload = NeKoNetworkExportResult(
            server="NeKo",
            session_id=sess.session_id,
            format="bnet",
            curation_file=curation,
            file=artifact_file_summary(
                out_path,
                session_id=sess.session_id,
            ),
            renamed_nodes=sorted(result["cleaned_names"]),
            duplicate_rules_removed=sorted(set(result["duplicates_removed"])),
        )
        return structured_report(text, payload)


@tool(
    title="Export NeKo to MaBoSS handoff",
    annotations=_NON_IDEMPOTENT_CLOSED,
    structured_output=True,
)
@session_locked
def export_neko_handoff(
        biological_context: NonEmptyString = Field(description="Biological question or modelling context that must remain attached to the network."),
        output_nodes: Optional[List[NonEmptyString]] = Field(None, description="Optional biologically meaningful MaBoSS output nodes. Original NeKo names are translated to sanitized BNET names."),
        artifact_prefix: HandoffArtifactPrefix = Field("neko_to_maboss", description="Safe prefix used for '<prefix>.bnet' and '<prefix>.handoff.json'. Choose a new prefix for every retained handoff."),
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID to export; omit to use the active/default session.")) -> Annotated[CallToolResult, NeKoHandoffExportResult]:
    """Export a versioned, integrity-protected NeKo-to-MaBoSS handoff.

    The tool writes a sanitized BNET plus a JSON handoff manifest into the
    session artifact directory. Existing handoffs are never overwritten.
    Declared outputs are translated to the exact node names stored in the BNET.
    """
    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(format_no_network_guidance())
    if not is_connected(network):
        raise RuntimeError(format_connectivity_guidance())

    out_dir = _export_dir(sess.session_id)
    bnet_path = safe_artifact_path(
        out_dir,
        f"{artifact_prefix}.bnet",
    )
    manifest_path = safe_artifact_path(
        out_dir,
        f"{artifact_prefix}.handoff.json",
    )
    existing = [
        path
        for path in (bnet_path, manifest_path)
        if path.exists()
    ]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite an existing NeKo handoff artifact: "
            + ", ".join(str(path) for path in existing)
            + ". Choose a different artifact_prefix."
        )

    neko_version = _neko_package_version()
    created_paths: list[Path] = []
    try:
        sanitizer_result = _export_sanitized_bnet(
            network,
            bnet_path,
            overwrite=False,
        )
        created_paths.append(bnet_path)
        nodes = bnet_node_names(bnet_path)

        renamed_nodes = sorted(
            str(node)
            for node in sanitizer_result.get("cleaned_names", set())
        )
        node_renames = {
            str(original): str(renamed)
            for original, renamed in sorted(
                sanitizer_result.get("name_mapping", {}).items()
            )
        }
        duplicate_rules_removed = sorted({
            str(node)
            for node in sanitizer_result.get("duplicates_removed", [])
        })

        requested_outputs = list(output_nodes or [])
        if len(requested_outputs) != len(set(requested_outputs)):
            raise ValueError(
                "output_nodes must not contain duplicate names."
            )
        translated_outputs = [
            node_renames.get(node, node)
            for node in requested_outputs
        ]
        if len(translated_outputs) != len(set(translated_outputs)):
            raise ValueError(
                "Declared output nodes collapse onto the same sanitized "
                "MaBoSS node. Select only one original name for each output."
            )
        unknown_outputs = sorted(set(translated_outputs) - set(nodes))
        if unknown_outputs:
            available_preview = ", ".join(nodes[:25])
            raise ValueError(
                "Declared output nodes are absent from the sanitized BNET: "
                + ", ".join(unknown_outputs)
                + f". Available nodes include: {available_preview}."
            )

        bnet_reference = handoff_artifact(
            bnet_path,
            server="NeKo",
            session_id=sess.session_id,
            role="neko_bnet",
        )
        curation = export_provenance(network, sess, bnet_reference,
                                    node_renames=node_renames,
                                    projection=sanitizer_result.get("library_projection"),
                                    history_payload=sanitizer_result.get("library_history"))
        if curation is not None:
            created_paths.append(Path(curation.path))
        manifest = NeKoToMaBoSSHandoffManifest(
            schema_version="2.1" if curation else "2.0",
            curation_file=curation,
            source_ancestry=[sess.source_import] if sess.source_import else [],
            source=HandoffProvenance(
                server="NeKo",
                session_id=sess.session_id,
                mcp_package=HandoffPackage(
                    name="mcp-biomodelling-servers",
                    version=__version__,
                ),
                modelling_package=HandoffPackage(
                    name="nekomata",
                    version=neko_version,
                ),
                operation="export_neko_handoff",
            ),
            biological_context=biological_context,
            network=HandoffNetwork(
                nodes=nodes,
                output_nodes=translated_outputs,
                renamed_nodes=renamed_nodes,
                node_renames=node_renames,
                duplicate_rules_removed=duplicate_rules_removed,
            ),
            history_state_id=_network_history_state_id(network),
            bnet_file=bnet_reference,
        )
        write_handoff_manifest(manifest_path, manifest)
        created_paths.append(manifest_path)
        created_paths.append(write_source_export(
            bnet_path, server="NeKo", session_id=sess.session_id,
            imports=[sess.source_import] if sess.source_import else [], overwrite=False,
            curation_file=curation))
        manifest_reference = handoff_artifact(
            manifest_path,
            server="NeKo",
            session_id=sess.session_id,
            role="parent_manifest",
        )
        payload = NeKoHandoffExportResult(
            server="NeKo",
            session_id=sess.session_id,
            manifest_file=manifest_reference,
            manifest=manifest,
            created_files=[str(path) for path in created_paths],
        )
        compact_result_manifests(payload, "manifest")
    except Exception:
        for path in reversed(created_paths):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Could not roll back incomplete handoff artifact %s",
                    path,
                    exc_info=True,
                )
        raise

    output_summary = (
        ", ".join(translated_outputs)
        if translated_outputs
        else (
            "none declared; select a small output set in MaBoSS before "
            "running a simulation"
        )
    )
    text = (
        "NeKo-to-MaBoSS handoff exported successfully.\n"
        f"  Manifest: {manifest_path}\n"
        f"  BNET: {bnet_path}\n"
        f"  Boolean nodes: {len(nodes)}\n"
        f"  Declared outputs: {output_summary}\n\n"
        "Next: pass the manifest path to the MaBoSS handoff import tool. If "
        "MaBoSS cannot read NeKo's files, pass the result of "
        "export_handoff_bundle(manifest_path) as handoff_bundle instead."
    )
    return structured_report(text, payload)


@tool(
    title="List genes and interactions",
    annotations=_READ_ONLY_CLOSED,
    structured_output=True,
)
@session_locked
def list_genes_and_interactions(
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to use the active/default session."),
        verbosity: NormalizedVerbosity = Field(DEFAULT_VERBOSITY, description="Output detail level: 'summary' (counts only), 'preview' (truncated table), 'full' (up to 100 rows)."),
        max_rows: int = Field(50, ge=1, le=100, description="Maximum rows to return in preview mode.")) -> Annotated[CallToolResult, NeKoNetworkInventoryResult]:
    """Return a Markdown table of all nodes and directed edges in the network.

    Equivalent to 'show the network'. Use filter_interactions() for targeted queries.
    """
    verbosity = normalize_verbosity(verbosity)
    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(E_NO_NET)

    try:
        df = sess.get_edges_df()
        if df is None:
            df = pd.DataFrame(columns=["source", "target", "Effect"])
        if "resources" in df.columns:
            df = df.drop(columns=["resources"])
        df = df[[c for c in ['source', 'target', 'Effect', 'Provenance'] if c in df.columns]]

        nodes = _node_records(network)
        row_limit = max_rows if verbosity == "preview" else 100
        returned_nodes = [] if verbosity == "summary" else nodes[:row_limit]
        returned_df = (
            df.head(0)
            if verbosity == "summary"
            else df.head(row_limit)
        )
        interactions = _interaction_records(returned_df)
        truncated = (
            len(returned_nodes) < len(nodes)
            or len(interactions) < len(df)
        )
        payload = NeKoNetworkInventoryResult(
            server="NeKo",
            session_id=sess.session_id,
            network_id=sess.network_id, state_id=_network_history_state_id(network),
            database_name=getattr(network, "database_name", None),
            verbosity=verbosity,
            total_node_count=len(nodes),
            total_interaction_count=len(df),
            returned_node_count=len(returned_nodes),
            returned_interaction_count=len(interactions),
            truncated=truncated,
            nodes=returned_nodes,
            interactions=interactions,
        )

        if verbosity == "summary":
            text = (
                f"Nodes: {len(nodes)}. Interactions: {len(df)}. "
                f"{SUMMARY_HINT}"
            )
            return structured_report(text, payload)

        node_rows = [
            {
                "Gene symbol": record.gene_symbol,
                "UniProt": record.uniprot,
                "Type": record.node_type,
            }
            for record in returned_nodes
        ]
        node_df = pd.DataFrame(
            node_rows,
            columns=["Gene symbol", "UniProt", "Type"],
        )
        node_table = (
            "_No nodes._"
            if node_df.empty
            else clean_for_markdown(node_df).to_markdown(
                index=False,
                tablefmt="plain",
            )
        )
        interaction_table = (
            "_Network loaded but contains no interactions._"
            if returned_df.empty
            else clean_for_markdown(returned_df.drop(columns=["Provenance"], errors="ignore")).to_markdown(
                index=False,
                tablefmt="plain",
            )
        )
        note = "\n\n_Result truncated._" if truncated else ""
        text = (
            f"Nodes ({len(nodes)} total):\n{node_table}\n\n"
            f"Interactions ({len(df)} total):\n{interaction_table}{note}"
        )
        return structured_report(text, payload)
    except Exception as e:
        raise RuntimeError(f"Unable to retrieve network data: {e}") from e

@tool(
    title="Find network paths",
    annotations=_READ_ONLY_CLOSED,
    structured_output=True,
)
@session_locked
def find_paths(
        source: Annotated[NonEmptyString, Field(description="Source gene symbol (path start).")],
        target: Annotated[NonEmptyString, Field(description="Target gene symbol (path end).")],
        maxlen: int = Field(3, ge=1, le=5, description="Maximum number of edges in a path (1-5; longer paths are slower to compute)."),
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to use the active/default session."),
        verbosity: NormalizedVerbosity = Field(DEFAULT_VERBOSITY, description="Output detail level: 'summary' (count only), 'preview'/'full' (path listing)."),
        max_paths: int = Field(20, ge=1, le=100, description="Maximum paths included in a detailed response; computation remains library-bounded by maxlen.")) -> Annotated[CallToolResult, NeKoPathSearchResult]:
    """Find and display all directed paths between two genes up to maxlen edges.

    Useful for verifying biological signal flow before BNET export.
    No path within maxlen does not establish disconnected components.
    """
    verbosity = normalize_verbosity(verbosity)
    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(E_NO_NET)
    with _stdout_capture_lock:
        buffer = io.StringIO()
        old_stdout = sys.stdout
        token = _path_output.set(buffer)
        try:
            # NeKo currently prints paths instead of returning them.
            sys.stdout = _ContextRoutedStdout(old_stdout)
            network.print_my_paths(source, target, maxlen=maxlen)

            raw_output = buffer.getvalue().strip()
            lines = [
                line.strip()
                for line in raw_output.splitlines()
                if line.strip()
            ]
            diagnostics = [line for line in lines if line.startswith(("Warning:", "Error:"))]
            lines = [line for line in lines if line not in diagnostics]
            if any(line.startswith("Error:") for line in diagnostics):
                raise ValueError("Invalid path endpoints: " + " ".join(diagnostics))
            parsed_paths = printed_paths(lines)
            payload = NeKoPathSearchResult(
                server="NeKo",
                session_id=sess.session_id,
                source=source,
                target=target,
                max_length=maxlen,
                has_output=bool(lines),
                output_line_count=len(lines),
                path_output_lines=lines[:max_paths] if verbosity != "summary" else [],
                paths=path_identities(network, parsed_paths[:max_paths]) if verbosity != "summary" else [],
                network_id=sess.network_id, state_id=_network_history_state_id(network),
                diagnostics=diagnostics,
                status="paths_found" if lines else "no_path_within_bound",
                truncated=len(lines) > (0 if verbosity == "summary" else max_paths),
            )

            if not lines:
                return structured_report(f"No directed path found within {maxlen} edges.", payload)
            if verbosity == "summary":
                text = f"Found {len(lines)} path lines. {SUMMARY_HINT}"
                return structured_report(text, payload)
            label = "Paths" if verbosity == "preview" else "Paths (bounded output)"
            text = label + ":\n" + "\n".join(lines[:max_paths])
            return structured_report(text, payload)

        except Exception as e:
            raise RuntimeError(f"Unable to find paths: {e}") from e
        finally:
            sys.stdout = old_stdout
            _path_output.reset(token)
            buffer.close()

@tool(
    title="Reset network",
    annotations=_DESTRUCTIVE_IDEMPOTENT_CLOSED,
    structured_output=True,
)
@session_locked
def reset_network(
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID to reset; omit to use the active/default session.")) -> str:
    """Discard the current network in the session without deleting the session itself.

    Use delete_session() to remove the session entirely, or create_network() to rebuild.
    """
    sess = ensure_session(session_id)
    sess.set_network(None)
    return f"Session {sess.session_id} network reset."


@tool(
    title="Clean generated files",
    annotations=_DESTRUCTIVE_IDEMPOTENT_CLOSED,
    structured_output=True,
)
@session_locked
def clean_generated_files(
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID whose artifact files (SIF, BNET, etc.) should be removed. Omit for the active/default session.")) -> Annotated[CallToolResult, NeKoArtifactCleanupResult]:
    """Delete all exported artifact files (SIF, BNET) for the given session."""
    sess = ensure_session(session_id)
    try:
        count = clean_artifacts(_SERVER_ROOT, sess.session_id)
        text = f"Cleaned {count} artifact file(s) from session {sess.session_id}."
        payload = NeKoArtifactCleanupResult(
            server="NeKo",
            session_id=sess.session_id,
            removed_count=count,
        )
        return structured_report(text, payload)
    except Exception as e:
        raise RuntimeError(f"Error during cleanup: {e}") from e

@tool(
    title="Remove bimodal interactions",
    annotations=_DESTRUCTIVE_IDEMPOTENT_CLOSED,
    structured_output=True,
)
@session_locked
def remove_bimodal_interactions(
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to use the active/default session.")) -> str:
    """Remove all bimodal (simultaneously activating and inhibiting) edges from the network.

    Bimodal interactions are ambiguous and block BNET export. This deletes every one,
    with its references, and can disconnect the network. Prefer edit_interactions
    (operation='set_effect') with evidence for edges whose sign matters.
    """
    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(E_NO_NET)
    if "Effect" not in network.edges.columns:
        raise RuntimeError("No 'Effect' column found in network.edges.")
    before = len(network.edges)
    network.remove_bimodal_interactions()
    _invalidate(sess)
    after = len(network.edges)
    removed = before - after
    return f"Removed {removed} bimodal interactions from the network."

@tool(
    title="Remove undefined interactions",
    annotations=_DESTRUCTIVE_IDEMPOTENT_CLOSED,
    structured_output=True,
)
@session_locked
def remove_undefined_interactions(
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to use the active/default session.")) -> str:
    """Remove all edges whose Effect is 'undefined' (unknown sign) from the network.

    Undefined interactions cannot be mapped to Boolean activations or inhibitions.
    Run after remove_bimodal_interactions() in the standard curation sequence.
    """
    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(E_NO_NET)
    if "Effect" not in network.edges.columns:
        raise RuntimeError("No 'Effect' column found in network.edges.")
    before = len(network.edges)
    network.remove_undefined_interactions()
    _invalidate(sess)
    after = len(network.edges)
    removed = before - after
    return f"Removed {removed} undefined interactions from the network."


@tool(
    title="List Boolean network files",
    annotations=_READ_ONLY_CLOSED,
    structured_output=True,
)
@session_locked
def list_bnet_files(
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID to query; omit to use the active/default session.")) -> Annotated[CallToolResult, NeKoArtifactFileListResult]:
    """List names of all .bnet files in the session artifact directory (newline-separated)."""
    sess = ensure_session(session_id)
    files = [
        path
        for path in list_artifacts(_SERVER_ROOT, session_id=sess.session_id)
        if path.suffix == ".bnet"
    ]
    if not files:
        text = (
            f"No .bnet files found in session {sess.session_id} "
            "artifact directory."
        )
    else:
        text = "\n".join(path.name for path in files)
    payload = NeKoArtifactFileListResult(
        server="NeKo",
        scope="session",
        session_id=sess.session_id,
        count=len(files),
        files=[
            artifact_file_summary(path, session_id=sess.session_id)
            for path in files
        ],
    )
    return structured_report(text, payload)

@tool(
    title="Get interaction references",
    annotations=_READ_ONLY_CLOSED,
    structured_output=True,
)
@session_locked
def get_references(
        node1: Annotated[NonEmptyString, Field(description="Gene symbol. Returns all edges where this gene is source or target.")],
        node2: Optional[NonEmptyString] = Field(None, description="Second gene symbol. When provided, returns only edges between node1 and node2 (either direction)."),
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to use the active/default session."),
        verbosity: NormalizedVerbosity = Field(DEFAULT_VERBOSITY, description="Output detail level: 'summary' (count only), 'preview'/'full' (Markdown table).")) -> Annotated[CallToolResult, NeKoReferenceQueryResult]:
    """Show literature references for interactions involving one or two genes.

    References are truncated to the first 5 per edge with a count of remaining.
    Useful for assessing interaction evidence before pruning.
    """
    verbosity = normalize_verbosity(verbosity)
    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(E_NO_NET)
    try:
        df = network.convert_edgelist_into_genesymbol()
    except Exception as e:
        raise RuntimeError(f"Unable to retrieve network edges: {e}") from e
    if df.empty:
        payload = NeKoReferenceQueryResult(
            server="NeKo",
            session_id=sess.session_id,
            network_id=sess.network_id, state_id=_network_history_state_id(network),
            database_name=getattr(network, "database_name", None),
            node1=node1,
            node2=node2,
            interaction_count=0,
            interactions=[],
        )
        return structured_report(
            "_No interactions found in the network._",
            payload,
        )
    # Filter by node(s)
    if node2:
        mask = ((df['source'] == node1) & (df['target'] == node2)) | ((df['source'] == node2) & (df['target'] == node1))
        filtered = df[mask].copy()
    else:
        mask = (df['source'] == node1) | (df['target'] == node1)
        filtered = df[mask].copy()
    if filtered.empty:
        payload = NeKoReferenceQueryResult(
            server="NeKo",
            session_id=sess.session_id,
            network_id=sess.network_id, state_id=_network_history_state_id(network),
            database_name=getattr(network, "database_name", None),
            node1=node1,
            node2=node2,
            interaction_count=0,
            interactions=[],
        )
        return structured_report("No matching interactions.", payload)
    # Only keep relevant columns
    cols = ['source', 'target', 'Effect', 'References', 'Provenance']
    filtered = filtered[[c for c in cols if c in filtered.columns]]
    interactions = _referenced_interaction_records(filtered)
    payload = NeKoReferenceQueryResult(
        server="NeKo",
        session_id=sess.session_id,
            network_id=sess.network_id, state_id=_network_history_state_id(network),
            database_name=getattr(network, "database_name", None),
        node1=node1,
        node2=node2,
        interaction_count=len(interactions),
        interactions=interactions,
    )
    # Truncate references for display
    def short_refs(refs):
        ref_list = _reference_list(refs)
        if len(ref_list) > 5:
            return '; '.join(ref_list[:5]) + f" (+{len(ref_list)-5} more)"
        return '; '.join(ref_list)
    display = filtered.drop(columns=["Provenance"], errors="ignore").copy()
    if "References" in display.columns:
        display['References'] = display['References'].apply(short_refs)
    # Clean for markdown
    if verbosity == "summary":
        text = f"References: {len(filtered)} interactions. {SUMMARY_HINT}"
        return structured_report(text, payload)
    md = clean_for_markdown(display).to_markdown(
        index=False,
        tablefmt="plain",
    )
    return structured_report(md, payload)

@tool(
    title="Set connection defaults",
    annotations=_IDEMPOTENT_CLOSED,
    structured_output=True,
)
@session_locked
def set_default_params(
        max_len: Optional[int] = Field(None, ge=1, le=4, description="Default maximum path length (1-4 edges). For longer searches, pass max_len explicitly to apply_global_connection; this default cannot store values above 4."),
        path_policy: Optional[PathPolicy] = Field(None, description="Default complete_connection path selection: 'one_shortest', 'all_shortest', or 'all_bounded'."),
        reuse_policy: Optional[ReusePolicy] = Field(None, description="Default complete_connection topology reuse: 'none', 'discovered_paths', or 'induced_subgraph'."),
        only_signed: Optional[bool] = Field(None, description="Default signed-only filter for complete_connection."),
        consensus: Optional[bool] = Field(None, description="Default requirement for resource-specific consensus sign flags."),
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to use the active/default session.")) -> str:
    """Persist completion defaults used by previews and later connection calls."""
    sess = ensure_session(session_id)
    sess.update_default_params(
        max_len=max_len,
        path_policy=path_policy,
        reuse_policy=reuse_policy,
        only_signed=only_signed,
        consensus=consensus,
    )
    return "Defaults updated." 

@tool(
    title="Filter interactions",
    annotations=_READ_ONLY_CLOSED,
    structured_output=True,
)
@session_locked
def filter_interactions(
        effect: Optional[List[NonEmptyString]] = Field(None, description="Effect types to keep, e.g. ['stimulation', 'inhibition']. Omit to include all effects."),
        source: Optional[NonEmptyString] = Field(None, description="Keep only edges where the source matches this gene symbol."),
        target: Optional[NonEmptyString] = Field(None, description="Keep only edges where the target matches this gene symbol."),
        nodes: Optional[NonEmptyStringList] = Field(None, description="Optional gene-symbol or UniProt set used by node_scope. Identifiers are resolved against the current in-memory network."),
        node_scope: NormalizedInteractionNodeScope = Field("incident", description="When nodes is provided: 'incident' keeps edges touching the set, 'internal' keeps edges with both endpoints in it, and 'boundary' keeps edges with exactly one endpoint in it."),
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to use the active/default session."),
        verbosity: NormalizedVerbosity = Field(DEFAULT_VERBOSITY, description="Output detail level: 'summary' (count), 'preview'/'full' (Markdown table)."),
        format: OutputFormat = Field("markdown", description="Output format: 'markdown' (default) or 'json'."),
        max_rows: int = Field(50, ge=1, le=500, description="Maximum rows returned in preview mode.")) -> Annotated[CallToolResult, NeKoInteractionFilterResult]:
    """Filter interactions by effect, scalar endpoints, or a node set.

    Non-destructive - does not modify the network; use remove_interaction() to permanently delete edges.
    """
    verbosity = normalize_verbosity(verbosity)
    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(E_NO_NET)
    df = sess.get_edges_df()
    if df is None:
        df = pd.DataFrame(columns=["source", "target", "Effect"])
    if effect and 'Effect' in df.columns:
        df = df[df['Effect'].isin(effect)]
    if source:
        df = df[df['source'] == source]
    if target:
        df = df[df['target'] == target]
    requested_nodes = None
    applied_node_scope = None
    if nodes:
        requested_nodes, resolved_nodes, _ = _resolve_requested_genes(
            network,
            df,
            nodes,
        )
        incident, internal, boundary = _partition_gene_set_edges(
            df,
            set(resolved_nodes),
        )
        df = {
            "incident": incident,
            "internal": internal,
            "boundary": boundary,
        }[node_scope]
        applied_node_scope = node_scope

    total_match_count = len(df)
    if verbosity == "summary" and format != "json":
        returned_df = df.head(0)
    elif verbosity == "full":
        returned_df = df.head(500)
    else:
        returned_df = df.head(max_rows)
    returned_df = returned_df[
        [
            column
            for column in ["source", "target", "Effect", "Provenance"]
            if column in returned_df.columns
        ]
    ]
    interactions = _interaction_records(returned_df)
    truncated = len(interactions) < total_match_count
    payload = NeKoInteractionFilterResult(
        server="NeKo",
        session_id=sess.session_id,
        network_id=sess.network_id, state_id=_network_history_state_id(network),
        database_name=getattr(network, "database_name", None),
        verbosity=verbosity,
        effect_filter=effect,
        source_filter=source,
        target_filter=target,
        node_filter=requested_nodes,
        node_scope=applied_node_scope,
        total_match_count=total_match_count,
        returned_count=len(interactions),
        truncated=truncated,
        interactions=interactions,
    )

    if format == "json":
        text = json.dumps(
            [record.model_dump(mode="json") for record in interactions],
            separators=(",", ":"),
        )
        return structured_report(text, payload)
    if total_match_count == 0:
        text = (
            "No interactions."
            if not any((effect, source, target, nodes))
            else "No matches."
        )
        return structured_report(text, payload)
    if verbosity == "summary":
        text = f"Filtered interactions: {total_match_count}. {SUMMARY_HINT}"
        return structured_report(text, payload)
    table = clean_for_markdown(returned_df.drop(columns=["Provenance"], errors="ignore")).to_markdown(
        index=False,
        tablefmt="plain",
    )
    text = table + (" (truncated)" if truncated else "")
    return structured_report(text, payload)


@tool(
    title="Create modelling session",
    annotations=_NON_IDEMPOTENT_CLOSED,
    structured_output=True,
)
def create_session(
        label: Optional[str] = Field(None, description="Optional human-readable label for this session (e.g. 'TP53-MYC cancer'). Stored on disk so the session can be rediscovered after a server restart.")) -> str:
    """Create a new isolated modelling session (always call before create_network).

    Each session holds its own Network object and default completion parameters.
    Prevents accidental reuse of a previous network when starting a new hypothesis.
    A unique UUID is assigned — use it in all subsequent tool calls.
    """
    with session_manager.create_session_scope(set_as_default=False) as sess:
        sid = sess.session_id
        versions = package_versions("NeKo")
        write_session_meta(
            _SERVER_ROOT,
            sid,
            server_name="NeKo",
            label=label,
            versions=versions,
        )
    label_info = f" ({label})" if label else ""
    return f"Created session: {sid}{label_info}\n{versions_line(versions)}"

@tool(
    title="List active sessions",
    annotations=_READ_ONLY_CLOSED,
    structured_output=True,
)
def list_sessions() -> Annotated[CallToolResult, NeKoSessionListResult]:
    """List all active sessions with network presence and basic node/edge counts."""
    data = session_manager.list_sessions()
    default_session_id = session_manager.get_default_session_id()
    payload = NeKoSessionListResult(
        server="NeKo",
        count=len(data),
        sessions=[
            NeKoSessionSummary(
                session_id=sid,
                created_at=meta["created_at"],
                last_accessed=meta["last_accessed"],
                is_default=sid == default_session_id,
                has_network=meta["has_network"],
                node_count=meta["nodes"],
                edge_count=meta["edges"],
                history_max_states=meta["history_max_states"],
            )
            for sid, meta in data.items()
        ],
    )
    if not data:
        return structured_report("No sessions.", payload)
    lines = ["Sessions:"]
    for sid, meta in data.items():
        lines.append(f"- {sid}: has_network={meta['has_network']} nodes={meta['nodes']} edges={meta['edges']}")
    return structured_report("\n".join(lines), payload)

@tool(
    title="List artifact sessions",
    annotations=_READ_ONLY_CLOSED,
    structured_output=True,
)
def list_artifact_sessions(
) -> Annotated[CallToolResult, NeKoArtifactSessionListResult]:
    """List all NeKo sessions that have artifact files on disk (including past server runs).

    Unlike list_sessions() which only shows in-memory sessions, this scans the
    artifacts/ directory and reads session_meta.json files, so previously created
    sessions are visible even after a server restart.

    Use the returned session_id and file paths to resume earlier work, e.g.:
      create_network(sif_file='/path/to/artifacts/<uuid>/Network.sif')
    """
    sessions = _list_artifact_sessions_on_disk(_SERVER_ROOT, server_name="NeKo")
    payload = NeKoArtifactSessionListResult(
        server="NeKo",
        count=len(sessions),
        sessions=[
            ArtifactSessionSummary(
                artifact_directory=session.get("artifact_directory"),
                legacy=bool(session.get("legacy", False)),
                session_id=str(session["session_id"]),
                server=str(session.get("server") or "unknown"),
                label=str(session["label"]) if session.get("label") else None,
                created_at=(
                    str(session["created_at"])
                    if session.get("created_at")
                    else None
                ),
                files=[str(filename) for filename in session.get("files", [])],
            )
            for session in sessions
        ],
    )
    if not sessions:
        return structured_report("No artifact sessions found on disk.", payload)
    lines = ["## NeKo Artifact Sessions (on disk)\n"]
    for s in sessions:
        sid = s["session_id"]
        label = s.get("label") or ""
        created = s.get("created_at", "")[:19].replace("T", " ")  # trim to YYYY-MM-DD HH:MM:SS
        files = s.get("files", [])
        lines.append(f"- **{sid}**" + (f" ({label})" if label else ""))
        if created:
            lines.append(f"  Created: {created} UTC")
        if files:
            lines.append(f"  Files: {', '.join(files)}")
        else:
            lines.append("  Files: (none)")
    return structured_report("\n".join(lines), payload)

@tool(
    title="Set default session",
    annotations=_IDEMPOTENT_CLOSED,
    structured_output=True,
)
def set_default_session(
        session_id: Annotated[NonEmptyString, Field(description="Session ID to make the active default; used when session_id is omitted in subsequent tool calls.")]) -> str:
    """Set the default session used when session_id is omitted in other tool calls."""
    ok = session_manager.set_default(session_id)
    if not ok:
        raise ValueError(f"Session not found: {session_id}")
    return "Default set."

@tool(
    title="Delete session",
    annotations=_DESTRUCTIVE_NON_IDEMPOTENT_CLOSED,
    structured_output=True,
)
def delete_session(
        session_id: Annotated[NonEmptyString, Field(description="Session ID to permanently delete (irreversible).")]) -> str:
    """Permanently delete a session and its in-memory network."""
    ok = session_manager.delete_session(session_id)
    if not ok:
        raise ValueError(f"Session not found: {session_id}")
    return "Deleted."

@tool(
    title="Show network status",
    annotations=_READ_ONLY_CLOSED,
    structured_output=True,
)
@session_locked
def status(
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to query the active/default session.")) -> Annotated[CallToolResult, NeKoNetworkStatusResult]:
    """Return a one-line session summary: session ID, node count, edge count."""
    sess, network = _session_network(session_id)
    if network is None:
        payload = NeKoNetworkStatusResult(
            server="NeKo",
            session_id=sess.session_id,
            has_network=False,
            node_count=0,
            interaction_count=0,
        )
        return structured_report(
            f"Session {sess.session_id}: no network.",
            payload,
        )
    df = sess.get_edges_df()
    edges = len(df) if df is not None else 0
    payload = NeKoNetworkStatusResult(
        server="NeKo",
        session_id=sess.session_id,
        has_network=True,
        network_id=sess.network_id, state_id=_network_history_state_id(network),
        database_name=getattr(network, "database_name", None),
        node_count=len(network.nodes),
        interaction_count=edges,
        universe_id=sess.network_universe_id,
    )
    text = (
        f"Session {sess.session_id}: "
        f"nodes={len(network.nodes)} edges={edges}."
    )
    return structured_report(text, payload)

# ===== Component & Strategy Tools =====
@tool(
    title="Preview connection impact",
    annotations=_READ_ONLY_OPEN,
    structured_output=True,
)
@session_locked
def preview_connection_impact(
        method: NormalizedConnectorMethod = Field("hubs", description="Suggestion strategy: 'hubs' (rank high-degree nodes), 'relax_max_len' (simulate +1 max_len), 'unsigned' (simulate allowing unsigned interactions)."),
        top_k: int = Field(10, ge=1, description="Number of hub genes to report when method='hubs'."),
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID; omit to use the active/default session."),
        format: OutputFormat = Field("markdown", description="Output format: 'markdown' (default) or 'json'."),
        verbosity: NormalizedVerbosity = Field(DEFAULT_VERBOSITY, description="Output detail level: 'summary', 'preview', or 'full'.")) -> Annotated[CallToolResult, NeKoConnectionPreviewResult]:
    """Preview possible repairs for a disconnected network without mutating it.

    Non-mutating scout: rank hub genes by degree, or simulate a parameter
    relaxation (relax_max_len/unsigned) on an in-memory copy to preview the
    predicted edge-count delta. Run before applying a connection strategy
    (connect_targeted_nodes, bridge_components, apply_global_connection) to
    estimate the benefit without committing to changes. Outputs Gene Symbols
    for readability.
    """
    verbosity = normalize_verbosity(verbosity)
    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(E_NO_NET)
        
    method = method.lower()
    
    u2s, _ = _get_translators(network)
    
    hub_candidates = []
    simulation = None
    rationale = ""
    
    # --- HUBS METHOD ---
    if method == 'hubs':
        deg = _edge_degrees(network.edges)
            
        if not deg:
            payload = NeKoConnectionPreviewResult(
                server="NeKo",
                session_id=sess.session_id,
                method=method,
                rationale="No edge data are available to calculate hubs.",
                suggestion_count=0,
                hub_candidates=[],
            )
            if format == "json":
                text = json.dumps(
                    payload.model_dump(mode="json"),
                    separators=(",", ":"),
                )
                return structured_report(text, payload)
            return structured_report(
                "No edge data available to calculate hubs.",
                payload,
            )

        maxd = max(deg.values()) if deg else 1
        
        # Sort by degree and take top_k
        ranked_uniprot = sorted(deg.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        # TRANSLATE BACK TO GENE SYMBOLS for the LLM
        for uid, d in ranked_uniprot:
            uniprot = _required_text(uid, field_name="hub identifier")
            hub_candidates.append(
                NeKoHubCandidate(
                    gene_symbol=_optional_text(u2s.get(uid)),
                    uniprot=uniprot,
                    relative_score=round(d / maxd, 3),
                    degree=d,
                )
            )
            
        rationale = 'High-degree nodes (hubs) may naturally act as bridges between isolated components.'

    # --- SIMULATION METHODS ---
    elif method in ('relax_max_len', 'unsigned'):
        try:
            # IN-MEMORY COPY
            net_copy = copy.deepcopy(network)
            params = sess.get_completion_params()
            
            if method == 'relax_max_len':
                params['maxlen'] = params.get('maxlen', 2) + 1
                rationale = f"Simulating connection expansion by increasing max path length to {params['maxlen']}."
            if method == 'unsigned':
                params['only_signed'] = False
                rationale = "Simulating connection expansion by allowing unsigned (unverified direction) interactions."
                
            before_e = len(net_copy.edges)
            
            # Run the completion strategy on the dummy copy
            net_copy.complete_connection(**params)
            after_e = len(net_copy.edges)
            
            simulation = NeKoConnectorSimulation(
                predicted_new_edges=max(after_e - before_e, 0),
                simulated_max_length=params.get("maxlen"),
                simulated_only_signed=params.get("only_signed"),
                simulated_path_policy=params.get("path_policy"),
                simulated_reuse_policy=params.get("reuse_policy"),
            )
            
        except Exception as e:
            raise RuntimeError(f"Connector simulation failed: {e}") from e
    else:
        raise ValueError(
            "Unsupported connector method. "
            "Use 'hubs', 'relax_max_len', or 'unsigned'."
        )

    suggestion_count = len(hub_candidates) if method == "hubs" else int(
        simulation is not None
    )
    payload = NeKoConnectionPreviewResult(
        server="NeKo",
        session_id=sess.session_id,
        method=method,
        rationale=rationale,
        suggestion_count=suggestion_count,
        hub_candidates=hub_candidates,
        simulation=simulation,
    )

    # --- FORMAT OUTPUT ---
    if format == "json":
        text = json.dumps(payload.model_dump(mode="json"), separators=(",", ":"))
        return structured_report(text, payload)
    if verbosity == "summary":
        text = f"{method}: {suggestion_count} suggestions. {SUMMARY_HINT}"
        return structured_report(text, payload)

    lines = [f"Candidate connectors ({method}):"]
    for candidate in hub_candidates:
        label = candidate.gene_symbol or candidate.uniprot
        lines.append(
            f"- **{label}**: relative_score={candidate.relative_score} "
            f"(edges={candidate.degree})"
        )
    if simulation is not None:
        lines.append(
            f"- Predicted new edges: {simulation.predicted_new_edges}"
        )
        lines.append(
            "- Parameters simulated: "
            f"max_len={simulation.simulated_max_length}, "
            f"only_signed={simulation.simulated_only_signed}, "
            f"path_policy={simulation.simulated_path_policy}, "
            f"reuse_policy={simulation.simulated_reuse_policy}"
        )
            
    if rationale:
        lines.append(f"\n*Rationale: {rationale}*")
        
    return structured_report("\n".join(lines), payload)

@tool(
    title="Bridge network components",
    annotations=_NON_IDEMPOTENT_OPEN,
    structured_output=True,
)
@session_locked
def bridge_components(
        comp_a: NonEmptyStringList = Field(..., description="First group: a list of actual Gene Symbols already present in the network (e.g. ['TP53', 'MDM2']). This is NOT the integer 'component_id' reported by analyze_connectivity() - pass the gene names belonging to that component instead."),
        comp_b: NonEmptyStringList = Field(..., description="Second group: a list of actual Gene Symbols already present in the network (e.g. ['EGFR', 'AKT1']). This is NOT the integer 'component_id' reported by analyze_connectivity() - pass the gene names belonging to that component instead."),
        max_len: int = Field(2, ge=1, description="Maximum path length for connecting edges."),
        mode: BridgeMode = Field("OUT", description="Edge direction mode: 'OUT', 'IN', or 'ALL'."),
        only_signed: Optional[bool] = Field(None, description="Restrict to signed interactions."),
        consensus: Optional[bool] = Field(None, description="Require resource-specific consensus sign flags."),
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID.")) -> str:
    """Connect two named groups of genes (e.g. two disconnected components) together.

    comp_a/comp_b must be the Gene Symbols themselves (as found in
    list_genes_and_interactions() or analyze_connectivity()'s `nodes` lists),
    never the numeric `component_id` that analyze_connectivity() reports for
    each component - that ID is a label for humans, not a valid gene name.
    """
    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(E_NO_NET)
    
    params = sess.get_completion_params()
    only_signed = only_signed if only_signed is not None else params.get('only_signed', True)
    consensus = consensus if consensus is not None else params.get('consensus', True)

    # 1. TRANSLATION LAYER: Gene Symbols -> Uniprot
    _, s2u = _get_translators(network)
    uniprot_a = [s2u.get(gene, gene) for gene in comp_a] # Fallback to input if not found
    uniprot_b = [s2u.get(gene, gene) for gene in comp_b]

    # 2. BACKEND MATH: Run strictly in Uniprot IDs
    try:
        network.connect_component(
            uniprot_a,
            uniprot_b,
            maxlen=max_len,
            mode=mode,
            only_signed=only_signed,
            consensus=consensus,
        )
        _invalidate(sess)
        
        df = sess.get_edges_df()
        return f"Successfully bridged components. Network now has {len(df) if df is not None else 0} edges."
    except Exception as e:
        raise RuntimeError(f"Bridging failed: {e}") from e

@tool(
    title="Connect targeted genes",
    annotations=_NON_IDEMPOTENT_OPEN,
    structured_output=True,
)
@session_locked
def connect_targeted_nodes(
        strategy: Annotated[TargetStrategy, Field(description="Targeted strategy.")],
        nodes: NonEmptyStringList = Field(..., description="Non-empty target genes (Gene Symbols) to connect or expand."),
        max_len: int = Field(1, ge=1, description="Max path length or upstream depth."),
        only_signed: Optional[bool] = Field(None, description="Override the session default and keep only signed interactions."),
        consensus: Optional[bool] = Field(None, description="Override the session default and require consensus-supported interactions."),
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID to update; omit to use the active/default session.")) -> str:
    """Integrate specific gene(s) into the existing network (upstream regulators or a dense subgroup).

    For whole-network closure strategies (including output-anchored topology
    mapping) use apply_global_connection() instead. See the cost guide in
    docs://neko/agent_manual before choosing a strategy on a large network.
    """
    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(E_NO_NET)
    
    params = sess.get_completion_params()
    osgn = only_signed if only_signed is not None else params.get('only_signed', True)
    cons = consensus if consensus is not None else params.get('consensus', True)

    # 1. TRANSLATION LAYER: Gene Symbols -> Uniprot
    _, s2u = _get_translators(network)
    uniprot_nodes = [s2u.get(n, n) for n in nodes]

    # 2. BACKEND MATH
    try:
        if strategy == "connect_to_upstream_nodes":
            network.connect_to_upstream_nodes(
                nodes_to_connect=uniprot_nodes,
                depth=max_len,
                only_signed=osgn,
                consensus=cons,
            )
        elif strategy == "connect_subgroup":
            network.connect_subgroup(
                group=uniprot_nodes,
                maxlen=max_len,
                only_signed=osgn,
                consensus=cons,
            )
        else:
            raise ValueError(
                "Unsupported targeted strategy. Use "
                "'connect_to_upstream_nodes' or 'connect_subgroup'."
            )

        _invalidate(sess)
        return f"Applied {strategy} to targeted nodes."
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Targeted strategy failed: {e}") from e

@tool(
    title="Apply global connection strategy",
    annotations=_NON_IDEMPOTENT_OPEN,
    structured_output=True,
)
@session_locked
def apply_global_connection(
        strategy: Annotated[GlobalStrategy, Field(description="Global connection strategy.")],
        max_len: Optional[int] = Field(None, ge=1, description="Maximum path length in edges; omit for the session default. Accepts 7 and other values above 4, unlike create_network and set_default_params."),
        path_policy: Optional[PathPolicy] = Field(None, description="[complete_connection] one_shortest selects one shortest directed route per search; all_shortest includes equally short alternatives. Omit for the session default."),
        reuse_policy: Optional[ReusePolicy] = Field(None, description="[complete_connection] Topology reuse; omit to use the session default."),
        direction: RadialDirection = Field("OUT", description="[connect_network_radially] Growth direction ('OUT' or 'IN')."),
        strategy_mode: Optional[AtopoStrategy] = Field(None, description="[connect_as_atopo] Underlying closure strategy to run first: 'radial' or 'complete'."),
        outputs: Optional[NonEmptyStringList] = Field(None, description="[connect_as_atopo] Non-empty output gene symbols to anchor the topology; the network is grown until connected to every output."),
        only_signed: Optional[bool] = Field(None, description="Override the session default and keep only signed interactions."),
        consensus: Optional[bool] = Field(None, description="Override the session default and require consensus-supported interactions."),
        session_id: Optional[NonEmptyString] = Field(None, description="Session ID to update; omit to use the active/default session.")) -> str:
    """Apply a whole-network closure strategy to resolve missing edges.

    'complete_connection' is the most expensive strategy (O(N^2) over every
    node pair) and is the most likely cause of runaway network growth on large
    seed sets. 'connect_as_atopo' loops until the network is fully connected
    to the declared outputs, so its cost is open-ended. Prefer
    connect_targeted_nodes() or bridge_components() to close specific gaps on
    large networks. See the cost guide in docs://neko/agent_manual.
    For one shortest route per pair, select path_policy='one_shortest' and an
    explicit max_len. Searches include all current nodes, including previously
    added intermediates; compare policies from the same seed-only history state.
    """
    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(E_NO_NET)
    
    params = sess.get_completion_params()
    selected_max_len = max_len if max_len is not None else params.get("maxlen", 2)
    osgn = only_signed if only_signed is not None else params.get('only_signed', True)
    cons = consensus if consensus is not None else params.get('consensus', True)
    selected_path_policy = (
        path_policy
        if path_policy is not None
        else params.get("path_policy", "one_shortest")
    )
    selected_reuse_policy = (
        reuse_policy
        if reuse_policy is not None
        else params.get("reuse_policy", "discovered_paths")
    )

    # TRANSLATION LAYER (only needed for output-anchored atopo)
    _, s2u = _get_translators(network)
    uniprot_outputs = [s2u.get(o, o) for o in outputs] if outputs else None

    try:
        if strategy == "complete_connection":
            network.complete_connection(
                maxlen=selected_max_len,
                path_policy=selected_path_policy,
                reuse_policy=selected_reuse_policy,
                only_signed=osgn,
                consensus=cons,
            )
        elif strategy == "connect_network_radially":
            network.connect_network_radially(
                max_len=selected_max_len,
                direction=direction,
                only_signed=osgn,
                consensus=cons,
            )
        elif strategy == "connect_as_atopo":
            network.connect_as_atopo(
                strategy=strategy_mode,
                max_len=selected_max_len,
                outputs=uniprot_outputs,
                only_signed=osgn,
                consensus=cons,
            )
        else:
            raise ValueError(
                "Unsupported global strategy. Use 'complete_connection', "
                "'connect_network_radially', or 'connect_as_atopo'."
            )

        _invalidate(sess)
        df = sess.get_edges_df()
        return f"Successfully applied global {strategy}. Edges now = {len(df) if df is not None else 0}."
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Global strategy failed: {e}") from e

@tool(
    title="Export NeKo to BioMASS handoff",
    annotations=_NON_IDEMPOTENT_CLOSED,
    structured_output=True,
)
@session_locked
def export_biomass_handoff(
    biological_context: Annotated[NonEmptyString, Field(description="Biological question and context to preserve with the ODE network.")],
    artifact_prefix: Annotated[HandoffArtifactPrefix, Field(description="Unused basename prefix for the network JSON and handoff manifest.")] = "neko_to_biomass",
    session_id: Annotated[Optional[NonEmptyString], Field(description="NeKo session ID; omit for the active default.")] = None,
) -> Annotated[CallToolResult, NeKoBioMASSHandoffExportResult]:
    """Export the curated graph with complete references and available mechanisms.

    Disconnected components and unresolved/unsigned interactions are retained;
    this handoff does not infer reactions, species states, or kinetic laws.
    """
    sess, network = _session_network(session_id)
    if network is None:
        raise RuntimeError(E_NO_NET)
    graph = ode_network(network)
    source = HandoffProvenance(
        server="NeKo", session_id=sess.session_id,
        mcp_package=HandoffPackage(name="mcp-biomodelling-servers", version=__version__),
        modelling_package=HandoffPackage(name="nekomata", version=_neko_package_version()),
        operation="export_biomass_handoff",
    )
    result = write_ode_handoff(_export_dir(sess.session_id), artifact_prefix, graph,
                              source, biological_context, _network_history_state_id(network),
                              curation_exporter=lambda artifact: export_provenance(network, sess, artifact))
    return structured_report(
        f"Exported {len(graph.edges)} referenced interactions for BioMASS.\n"
        f"  Manifest: {result.manifest_file.path}\n\n"
        "Next: pass the manifest path to BioMASS import_neko_handoff. If BioMASS "
        "cannot read NeKo's files, pass the result of "
        "export_handoff_bundle(manifest_path) as handoff_bundle instead.",
        result,
    )


if __name__ == "__main__":
    mcp.run()
