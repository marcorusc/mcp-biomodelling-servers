"""Session-scoped Universe preparation and token-bounded inspection."""

from typing import Annotated, Literal

from pydantic import Field

from mcp_biomodelling_servers.artifact_manager import get_artifact_dir
from mcp_biomodelling_servers.inline_sources import MAX_INLINE_SOURCE_CHARS

from ..app import tool
from ..contracts import (
    NON_IDEMPOTENT_OPEN,
    READ_ONLY_CLOSED,
    NonEmptyString,
    UniverseFilters,
    UniverseSource,
)
from ..services.universes import prepare_universe
from ..session_manager import ensure_session
from ..src.helpers import _SERVER_ROOT, session_locked
from ..src.structured_outputs import NeKoUniverseSummary


@tool(title="Prepare interaction Universe", annotations=NON_IDEMPOTENT_OPEN, structured_output=True)
@session_locked
def create_universe(
    sources: Annotated[list[UniverseSource] | None, Field(min_length=1, max_length=8, description="Built-in providers and their options. Supply this OR one external resource input.")] = None,
    resource_file: Annotated[NonEmptyString | None, Field(description="Absolute path to an externally filtered TSV, CSV or JSON resource table; at most 128 MiB.")] = None,
    resource_text: Annotated[str, Field(max_length=MAX_INLINE_SOURCE_CHARS, description="Complete external table content when this server cannot read the caller's files. Use instead of resource_file; empty means omitted.")] = "",
    resource_format: Annotated[Literal["tsv", "csv", "json"], Field(description="External table format. JSON accepts a saved Universe snapshot or an interactions array with optional attributes.")] = "tsv",
    column_mapping: Annotated[dict[NonEmptyString, NonEmptyString] | None, Field(description="External column renames, original name to NeKo name; e.g. from→source, to→target, sign→effect.")] = None,
    filters: Annotated[UniverseFilters | None, Field(description="Explicit resource filtering, independent of later network seeds. Omit to retain all interactions.")] = None,
    merge_effects: Annotated[bool, Field(description="Use NeKo evidence aggregation for aligned endpoints. False retains rows, but networks can select the first duplicate pair's sign; true preserves opposing signs as bimodal.")] = False,
    session_id: Annotated[NonEmptyString | None, Field(description="Session owning the prepared Universe. Reuse this session when creating its network.")] = None,
) -> NeKoUniverseSummary:
    """Prepare a reusable, fixed Universe without building or replacing a network.

    Use exactly one of sources, resource_file or resource_text. Provider options
    use NeKo's public loaders. The returned JSON snapshot preserves resource
    evidence and aliases and can be imported again with resource_format='json'.
    Malformed records, ambiguous aliases, and mixed effect/sign-flag columns
    are rejected before filtering. Use one sign representation per table.
    To compare PSP with PhosphoSIGNOR, use separate Universes; configure the
    latter with representation='phosphosite', identifiers='genesymbol', and
    effect_scope='activity'. See the phosphosite recipe in docs://neko/agent_manual.
    """
    # Plain str above keeps the SDK from pre-decoding inline JSON into a dict.
    sess = ensure_session(session_id)
    result = prepare_universe(
        sources=sources, resource_file=resource_file, resource_text=resource_text or None,
        resource_format=resource_format, column_mapping=column_mapping or {},
        filters=filters or UniverseFilters.model_validate({}), merge_effects=merge_effects,
        directory=get_artifact_dir(_SERVER_ROOT, sess.session_id) / "universes",
        session_id=sess.session_id,
    )
    sess.universes[result.universe_id] = result
    return result


@tool(title="Inspect Universe dimensions", annotations=READ_ONLY_CLOSED, structured_output=True)
@session_locked
def inspect_universe(
    universe_id: Annotated[NonEmptyString, Field(description="Universe ID returned by create_universe.")],
    session_id: Annotated[NonEmptyString | None, Field(description="Session owning the Universe; omit for the active/default session.")] = None,
) -> NeKoUniverseSummary:
    """Return only dimensions, source/filter flags and bounded warnings; no rows."""
    sess = ensure_session(session_id)
    try:
        return sess.universes[universe_id].model_copy(deep=True)
    except KeyError as exc:
        raise ValueError("Unknown Universe in this session. Call create_universe first.") from exc
