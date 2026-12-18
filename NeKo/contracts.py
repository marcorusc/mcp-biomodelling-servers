"""Public input contracts and behavioural annotations for NeKo MCP tools."""

from __future__ import annotations

from typing import Annotated, Literal

from mcp.types import ToolAnnotations
from pydantic import BeforeValidator, Field, model_validator

from mcp_biomodelling_servers.structured_outputs import StructuredOutputModel


def _lower_string(value: object) -> object:
    """Normalize values whose public contract is case-insensitive."""
    return value.lower() if isinstance(value, str) else value


NonEmptyString = Annotated[
    str,
    Field(
        min_length=1,
        pattern=r".*\S.*",
        description=(
            "A non-empty string containing at least one non-whitespace "
            "character."
        ),
    ),
]
NonEmptyStringList = Annotated[list[NonEmptyString], Field(min_length=1)]

Database = Literal["omnipath", "signor"]


class UniverseSource(StructuredOutputModel):
    """Options passed to one public NeKo resource loader."""

    provider: Literal["omnipath", "signor", "psp", "phosphosignor", "huri"]
    path: NonEmptyString | None = Field(None, description="Local SIGNOR TSV for SIGNOR or PhosphoSIGNOR.")
    normalize_entities: bool | None = Field(None, description="SIGNOR/PhosphoSIGNOR entity normalization; defaults to NeKo's true. False retains original SIGNOR group IDs and skips entity-dictionary lookups. Use with path for local preparation; true may download missing dictionaries even with a local TSV.")
    organism: Literal["human", "mouse", "rat"] | None = Field(None, description="PSP organism; defaults to human.")
    kinase_substrate: NonEmptyString | None = Field(None, description="Optional local PSP kinase-substrate TSV.")
    regulatory_sites: NonEmptyString | None = Field(None, description="Optional local PSP regulatory-sites TSV.")
    representation: Literal["activity", "phosphosite"] | None = Field(None, description="PhosphoSIGNOR node structure, independent of effect_scope; defaults to activity.")
    identifiers: Literal["uniprot", "genesymbol"] | None = Field(None, description="PhosphoSIGNOR endpoint naming; use genesymbol to align with PSP.")
    effect_scope: Literal["all", "activity"] | None = Field(None, description="PhosphoSIGNOR evidence qualification; defaults to all. Activity restricts evidence to activity effects; all can add edges and shorter routes.")
    include_scores: bool | None = Field(None, description="Download optional PhosphoSIGNOR scores; scores never determine signs.")
    scores: NonEmptyString | None = Field(None, description="Optional local PhosphoSIGNOR score table.")

    @model_validator(mode="after")
    def provider_options(self):
        allowed = {
            "omnipath": set(), "huri": set(), "signor": {"path", "normalize_entities"},
            "psp": {"organism", "kinase_substrate", "regulatory_sites"},
            "phosphosignor": {"path", "normalize_entities", "representation", "identifiers", "effect_scope", "include_scores", "scores"},
        }
        options = self.model_dump(exclude_none=True).keys() - {"provider"}
        if unsupported := options - allowed[self.provider]:
            raise ValueError(f"Unsupported {self.provider} options: {sorted(unsupported)}")
        return self


class UniverseFilters(StructuredOutputModel):
    """Explicit filtering of resource endpoints, independent of network seeds."""

    only_signed: bool = Field(False, description="Exclude undefined interactions, retaining bimodal and complex-formation interactions as NeKo connection methods do.")
    include_nodes: list[NonEmptyString] | None = Field(None, min_length=1, max_length=10000, description="Retain only interactions whose two canonical endpoints or known aliases are in this list. This removes other potential path intermediates.")
    exclude_nodes: list[NonEmptyString] | None = Field(None, min_length=1, max_length=10000, description="Remove interactions touching these canonical endpoints or known aliases.")


PathPolicy = Literal["one_shortest", "all_shortest", "all_bounded"]
ReusePolicy = Literal["none", "discovered_paths", "induced_subgraph"]
NormalizedVerbosity = Annotated[
    Literal["summary", "preview", "full"],
    BeforeValidator(_lower_string),
]
NormalizedExportFormat = Annotated[
    Literal["sif", "bnet", "history"],
    BeforeValidator(_lower_string),
]
HandoffArtifactPrefix = Annotated[
    str,
    Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9_-])?$",
        description=(
            "Safe basename prefix for the paired .bnet and .handoff.json "
            "artifacts. Directory components and a trailing dot are forbidden."
        ),
    ),
]
OutputFormat = Literal["markdown", "json"]
NormalizedConnectorMethod = Annotated[
    Literal["hubs", "relax_max_len", "unsigned"],
    BeforeValidator(_lower_string),
]
NormalizedInteractionNodeScope = Annotated[
    Literal["incident", "internal", "boundary"],
    BeforeValidator(_lower_string),
]
NormalizedConnectivityMode = Annotated[
    Literal["weak", "strong"],
    BeforeValidator(_lower_string),
]
BridgeMode = Literal["OUT", "IN", "ALL"]
TargetStrategy = Literal[
    "connect_to_upstream_nodes",
    "connect_subgroup",
]
AtopoStrategy = Literal["radial", "complete"]
GlobalStrategy = Literal[
    "complete_connection",
    "connect_network_radially",
    "connect_as_atopo",
]
RadialDirection = Literal["OUT", "IN"]


READ_ONLY_CLOSED = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
READ_ONLY_OPEN = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=True,
)
IDEMPOTENT_CLOSED = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
NON_IDEMPOTENT_CLOSED = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=False,
)
NON_IDEMPOTENT_OPEN = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=False,
    open_world_hint=True,
)
DESTRUCTIVE_IDEMPOTENT_CLOSED = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=True,
    open_world_hint=False,
)
DESTRUCTIVE_NON_IDEMPOTENT_CLOSED = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=False,
    open_world_hint=False,
)
DESTRUCTIVE_NON_IDEMPOTENT_OPEN = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=False,
    open_world_hint=True,
)
