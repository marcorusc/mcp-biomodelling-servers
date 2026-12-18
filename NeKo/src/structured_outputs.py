"""Validated scientific output contracts for NeKo MCP tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from mcp_biomodelling_servers.structured_outputs import StructuredOutputModel

Verbosity = Literal["summary", "preview", "full"]
ConnectorMethod = Literal["hubs", "relax_max_len", "unsigned"]
PathPolicy = Literal["one_shortest", "all_shortest", "all_bounded"]
ReusePolicy = Literal["none", "discovered_paths", "induced_subgraph"]
InteractionNodeScope = Literal["incident", "internal", "boundary"]
ConnectivityMode = Literal["weak", "strong"]


class NeKoScientificResult(StructuredOutputModel):
    """Fields shared by NeKo scientific query results."""

    server: Literal["NeKo"]
    session_id: str = Field(min_length=1)


class NeKoNodeRecord(StructuredOutputModel):
    """Stable biological identifiers for one network node."""

    gene_symbol: str | None = None
    uniprot: str | None = None
    node_type: str | None = None


class NeKoInteractionRecord(StructuredOutputModel):
    """One directed signalling interaction."""

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    effect: str | None = None
    provenance: dict[str, Any] | None = Field(default=None, exclude_if=lambda v: v is None)


class NeKoReferencedInteractionRecord(NeKoInteractionRecord):
    """One interaction and its complete normalized reference list."""

    reference_count: int = Field(ge=0)
    references: list[str]


class NeKoNetworkStatusResult(NeKoScientificResult):
    """Machine-readable status for one NeKo network session."""

    has_network: bool
    node_count: int = Field(ge=0)
    interaction_count: int = Field(ge=0)
    network_id: str | None = None
    state_id: int | None = None
    database_name: str | None = None
    universe_id: str | None = Field(default=None, exclude_if=lambda v: v is None)


class NeKoUniverseSummary(NeKoScientificResult):
    """Bounded Universe dimensions and provenance; never contains table rows."""

    universe_id: str
    node_count: int = Field(ge=0)
    interaction_count: int = Field(ge=0)
    unsigned_count: int = Field(ge=0)
    conflicting_count: int = Field(ge=0)
    source_names: list[str]
    only_signed: bool
    merge_effects: bool
    filtered: bool
    snapshot_file: str
    sha256: str
    warnings: list[str] = Field(default_factory=list, max_length=3)


class NeKoNetworkInventoryResult(NeKoScientificResult):
    """Nodes and interactions returned by ``list_genes_and_interactions``."""

    verbosity: Verbosity
    total_node_count: int = Field(ge=0)
    total_interaction_count: int = Field(ge=0)
    returned_node_count: int = Field(ge=0)
    returned_interaction_count: int = Field(ge=0)
    truncated: bool
    nodes: list[NeKoNodeRecord]
    interactions: list[NeKoInteractionRecord]
    network_id: str | None = None
    state_id: int | None = None
    database_name: str | None = None


class NeKoPathSearchResult(NeKoScientificResult):
    """Captured output from NeKo's print-based path search API."""

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    max_length: int = Field(ge=1)
    has_output: bool
    output_line_count: int = Field(ge=0)
    path_output_lines: list[str]
    paths: list[list[dict]] = Field(default_factory=list, exclude_if=lambda value: not value)
    network_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    state_id: int | None = Field(default=None, exclude_if=lambda value: value is None)
    status: str = "unknown"
    diagnostics: list[str] = Field(default_factory=list)
    truncated: bool = False


class NeKoReferenceQueryResult(NeKoScientificResult):
    """Literature evidence for interactions matching one or two nodes."""

    node1: str = Field(min_length=1)
    node2: str | None = None
    interaction_count: int = Field(ge=0)
    interactions: list[NeKoReferencedInteractionRecord]
    network_id: str | None = None
    state_id: int | None = None
    database_name: str | None = None


class NeKoInteractionFilterResult(NeKoScientificResult):
    """Interactions matching the requested effect and endpoint filters."""

    verbosity: Verbosity
    effect_filter: list[str] | None = None
    source_filter: str | None = None
    target_filter: str | None = None
    node_filter: list[str] | None = None
    node_scope: InteractionNodeScope | None = None
    total_match_count: int = Field(ge=0)
    returned_count: int = Field(ge=0)
    truncated: bool
    interactions: list[NeKoInteractionRecord]
    network_id: str | None = None
    state_id: int | None = None
    database_name: str | None = None


class NeKoGeneSetComponent(StructuredOutputModel):
    """One connected component of a requested-gene induced subgraph."""

    component_id: int = Field(ge=0)
    size: int = Field(ge=1)
    genes: list[str]


class NeKoGeneSetAnalysisResult(NeKoScientificResult):
    """Deterministic audit of a requested set against the current network."""

    connectivity: ConnectivityMode
    requested_genes: list[str]
    resolved_genes: list[str]
    missing_genes: list[str]
    requested_count: int = Field(ge=0)
    resolved_count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    internal_edge_count: int = Field(ge=0)
    boundary_edge_count: int = Field(ge=0)
    induced_isolate_count: int = Field(ge=0)
    induced_isolates: list[str]
    component_count: int = Field(ge=0)
    largest_component_size: int = Field(ge=0)
    components: list[NeKoGeneSetComponent]
    returned_internal_edge_count: int = Field(ge=0)
    returned_boundary_edge_count: int = Field(ge=0)
    truncated: bool
    internal_edges: list[NeKoInteractionRecord]
    boundary_edges: list[NeKoInteractionRecord]


class NeKoComponentRecord(StructuredOutputModel):
    """One undirected connected component of the current network."""

    component_id: int = Field(ge=0)
    size: int = Field(ge=1)
    average_degree: float = Field(ge=0)
    nodes: list[NeKoNodeRecord]


class NeKoConnectivityResult(NeKoScientificResult):
    """Isolated nodes and full connected-component membership for the network."""

    total_node_count: int = Field(ge=0)
    disconnected_count: int = Field(ge=0)
    all_nodes_have_interactions: bool
    disconnected_nodes: list[NeKoNodeRecord]
    component_count: int = Field(ge=0)
    largest_component_size: int = Field(ge=0)
    components: list[NeKoComponentRecord]


class NeKoHubCandidate(StructuredOutputModel):
    """A high-degree node suggested as a possible connector."""

    gene_symbol: str | None = None
    uniprot: str = Field(min_length=1)
    relative_score: float = Field(ge=0, le=1)
    degree: int = Field(ge=0)


class NeKoConnectorSimulation(StructuredOutputModel):
    """Predicted effect of a non-mutating connection-parameter simulation."""

    predicted_new_edges: int = Field(ge=0)
    simulated_max_length: int | None = Field(default=None, ge=1)
    simulated_only_signed: bool | None = None
    simulated_path_policy: PathPolicy | None = None
    simulated_reuse_policy: ReusePolicy | None = None


class NeKoConnectionPreviewResult(NeKoScientificResult):
    """Candidates or simulation results returned by ``preview_connection_impact``."""

    method: ConnectorMethod
    rationale: str
    suggestion_count: int = Field(ge=0)
    hub_candidates: list[NeKoHubCandidate]
    simulation: NeKoConnectorSimulation | None = None
