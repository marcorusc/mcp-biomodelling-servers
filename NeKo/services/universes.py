"""Prepare resource tables through NeKo and retain portable, fixed snapshots."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from mcp_biomodelling_servers.artifact_manager import safe_artifact_path

from ..contracts import UniverseFilters, UniverseSource
from ..src.structured_outputs import NeKoUniverseSummary

MAX_RESOURCE_BYTES = 128 * 1024 * 1024
SNAPSHOT_SCHEMA = "neko-universe"
# A valid quoted evidence field can exceed csv's 128 KiB default. This only
# raises the parser ceiling; input and serialized snapshot limits still apply.
csv.field_size_limit(max(csv.field_size_limit(), MAX_RESOURCE_BYTES))


def read_file(path: str) -> bytes:
    source = Path(path)
    if not source.is_absolute():
        raise ValueError("Resource files must use absolute paths.")
    with source.open("rb") as stream:
        content = stream.read(MAX_RESOURCE_BYTES + 1)
    if len(content) > MAX_RESOURCE_BYTES:
        raise ValueError("Resource files are limited to 128 MiB.")
    return content


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def read_table(content: bytes, resource_format: str) -> pd.DataFrame:
    text = content.decode("utf-8-sig")
    if resource_format == "json":
        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate JSON object key: {key[:80]!r}.")
                result[key] = value
            return result

        def reject_constant(_):
            raise ValueError("JSON values must be finite; NaN and Infinity are not supported.")

        payload = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
        if not isinstance(payload, dict) or not isinstance(payload.get("interactions"), list):
            raise ValueError("JSON requires an interactions array and optional attributes object.")
        if "schema" in payload and (
            payload["schema"] != SNAPSHOT_SCHEMA or payload.get("schema_version") != "1.0"
        ):
            raise ValueError("Unsupported Universe snapshot schema or version.")
        attributes = payload.get("attributes", {})
        if not isinstance(attributes, dict):
            raise ValueError("Universe attributes must be a JSON object.")
        columns = payload.get("columns")
        if "columns" in payload:
            if not isinstance(columns, list) or not all(isinstance(c, str) and c.strip() for c in columns):
                raise ValueError("Universe columns must be an array of nonempty column names.")
            if len(columns) != len(set(columns)):
                raise ValueError("Universe columns must be unique.")
        declared = set(columns) if columns is not None else None
        for index, row in enumerate(payload["interactions"], 1):
            if not isinstance(row, dict):
                raise ValueError(f"JSON interaction record {index} must be an object.")
            if declared is not None and (extra := row.keys() - declared):
                key = sorted(extra)[0]
                raise ValueError(f"JSON interaction record {index} contains undeclared column {key[:80]!r}.")
        # Object dtype avoids float inference rounding large numeric references
        # when a different record omits that optional column.
        table = pd.DataFrame(payload["interactions"], columns=columns, dtype=object)
        table.attrs = attributes
        return table
    if resource_format not in {"csv", "tsv"}:
        raise ValueError("Resource format must be csv, tsv or json.")
    reader = csv.reader(io.StringIO(text, newline=""), delimiter="\t" if resource_format == "tsv" else ",", strict=True)
    header = None
    rows = []
    record = 0
    try:
        for row in reader:
            if not row:  # Ignore blank records, but preserve explicit empty fields.
                continue
            if header is None:
                header = row
                if any(not name.strip() for name in header):
                    raise ValueError("Resource header column names must be nonempty.")
                if len(header) != len(set(header)):
                    raise ValueError("Resource header column names must be unique.")
                continue
            record += 1
            if len(row) != len(header):
                raise ValueError(f"Resource record {record} has {len(row)} fields; expected {len(header)}.")
            rows.append(row)
    except csv.Error as exc:
        raise ValueError(f"Invalid quoting in resource record {record + 1}.") from exc
    if header is None:
        raise ValueError("Resource table requires a header.")
    # One authoritative parse preserves identifiers, quotes and evidence text.
    return pd.DataFrame(rows, columns=header, dtype=object)


def validate_endpoints(table: pd.DataFrame) -> None:
    if not table.columns.is_unique:
        raise ValueError("Resource column names must be unique after column mapping.")
    if not {"source", "target"}.issubset(table.columns):
        raise ValueError("Resources require source and target columns; supply column_mapping if needed.")
    for column in ("source", "target"):
        if any(not isinstance(value, str) or not value.strip() for value in table[column]):
            raise ValueError(f"Every {column} endpoint must be a nonempty string.")
    for key in ("node_aliases", "node_labels"):
        mapping = table.attrs.get(key, {})
        if not isinstance(mapping, dict) or any(
            not isinstance(item, str) or not item.strip()
            for pair in mapping.items() for item in pair
        ):
            raise ValueError(f"{key} must map nonempty identifiers to nonempty strings.")


def validate_sign_representation(table: pd.DataFrame) -> None:
    """Reject ambiguous columns before NeKo's table-wide effect conversion."""
    if "effect" in table and {"is_stimulation", "is_inhibition", "form_complex"}.intersection(table.columns):
        raise ValueError(
            "Mixed sign representations: use effect for the entire table, or use "
            "is_stimulation/is_inhibition/form_complex flags and remove the effect column. "
            "NeKo's effect conversion can overwrite explicit flags, even on rows without an effect."
        )


def validate_identities(frames: dict[str, pd.DataFrame]) -> dict[str, str]:
    """Resolve aliases over all original endpoints, before filtering or merging."""
    from neko.core.tools import normalize_phosphosite_identifier

    endpoints = set().union(*(set(frame["source"]) | set(frame["target"]) for frame in frames.values()))
    aliases: dict[str, str] = {}
    for frame in frames.values():
        for alias, target in frame.attrs.get("node_aliases", {}).items():
            if alias in aliases and aliases[alias] != target:
                raise ValueError(f"Conflicting resource aliases in node_aliases: {alias[:80]!r}.")
            if alias in endpoints and alias != target:
                raise ValueError(f"node_aliases redirects canonical endpoint {alias[:80]!r}.")
            aliases[alias] = target
    resolved: dict[str, str] = {}
    for alias in aliases:
        trail: set[str] = set()
        target = alias
        while target in aliases and aliases[target] != target and target not in resolved:
            if target in trail:
                raise ValueError(f"node_aliases contains a cycle at {target[:80]!r}.")
            trail.add(target)
            target = aliases[target]
        target = resolved.get(target, target)
        if target not in endpoints:
            raise ValueError(f"node_aliases target is not a canonical endpoint for {alias[:80]!r}.")
        resolved[alias] = target
        resolved.update(dict.fromkeys(trail, target))
    for alias, target in list(resolved.items()):
        normalized = normalize_phosphosite_identifier(alias)
        if normalized is not None:
            if (normalized in endpoints and normalized != target) or resolved.get(normalized, target) != target:
                raise ValueError(f"node_aliases conflicts with normalized phosphosite {alias[:80]!r}.")
            resolved[normalized] = target
    for endpoint in endpoints:
        normalized = normalize_phosphosite_identifier(endpoint)
        if normalized is None:
            continue
        if (normalized in endpoints and normalized != endpoint) or resolved.get(normalized, endpoint) != endpoint:
            raise ValueError(f"Ambiguous normalized phosphosite endpoint {endpoint[:80]!r}.")
        resolved[normalized] = endpoint
    return resolved


def retain_identities(table: pd.DataFrame, aliases: dict[str, str]) -> None:
    """Keep only usable mappings; alias targets need labels for NeKo's resolver."""
    endpoints = set(table["source"]) | set(table["target"])
    labels = table.attrs.get("node_labels", {})
    kept = {alias: target for alias, target in aliases.items() if target in endpoints}
    targets = set(kept.values())
    table.attrs["node_aliases"] = kept
    table.attrs["node_labels"] = {
        endpoint: labels.get(endpoint, endpoint)
        for endpoint in endpoints if endpoint in labels or endpoint in targets
    }


def normalize_consensus(table: pd.DataFrame) -> None:
    """Use NeKo's Boolean normalization for its otherwise unparsed consensus flags."""
    from neko.inputs import Universe

    columns = [name for name in ("consensus_direction", "consensus_stimulation", "consensus_inhibition") if name in table]
    if not columns:
        return
    # The public loader normalizes its three sign flags but leaves consensus
    # values unchanged. Route these through the same parser, without effect
    # labels that could override them (e.g. the string 'false' must be False).
    mapping = dict(zip(columns, ["is_stimulation", "is_inhibition", "form_complex"], strict=False))
    flags = table[["source", "target", *columns]].rename(columns=mapping)
    flags.attrs = {}
    try:
        normalized = Universe(flags).interactions
    except ValueError as exc:
        raise ValueError(f"Invalid Boolean value in consensus fields: {', '.join(columns)}.") from exc
    for column, flag in mapping.items():
        table[column] = normalized[flag].to_numpy()


def write_snapshot(path: Path, content: bytes) -> None:
    """Publish complete bytes exclusively; an interrupted write leaves no snapshot."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.link(temporary, path)  # Atomic and fails if the final name already exists.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare_universe(
    *, sources: list[UniverseSource] | None, resource_file: str | None,
    resource_text: str | None, resource_format: str, column_mapping: dict[str, str],
    filters: UniverseFilters, merge_effects: bool, directory: Path, session_id: str,
) -> NeKoUniverseSummary:
    # Deferred: registering and inspecting the tools must not import providers.
    from neko import inputs
    from neko.core.history import json_value
    from neko.inputs import Universe

    if sum(value is not None for value in (sources, resource_file, resource_text)) != 1:
        raise ValueError("Supply exactly one of sources, resource_file or resource_text.")
    if sources is not None and not sources:
        raise ValueError("sources must contain at least one provider.")
    if sources is not None and column_mapping:
        raise ValueError("column_mapping applies only to external resource tables.")

    source_records: list[dict[str, Any]] = []
    frames = {}
    if sources is not None:
        for index, source in enumerate(sources):
            options = source.model_dump(exclude_none=True, exclude={"provider"})
            files = {
                key: {"path": value, "sha256": digest(read_file(value))}
                for key, value in options.items()
                if key in {"path", "kinase_substrate", "regulatory_sites", "scores"}
            }
            loader = getattr(inputs, "phosphosite" if source.provider == "psp" else source.provider)
            frame = loader(**options).interactions
            for file in files.values():
                if digest(read_file(file["path"])) != file["sha256"]:
                    raise ValueError("A resource file changed while its provider was loading.")
            frames[f"{source.provider}_{index + 1}"] = frame
            source_records.append({"provider": source.provider, "options": options, "files": files})
    else:
        if resource_file is not None:
            content = read_file(resource_file)
        else:
            assert resource_text is not None  # Exactly one input was validated above.
            content = resource_text.encode("utf-8")
        frame = read_table(content, resource_format)
        if unknown := column_mapping.keys() - set(frame.columns):
            raise ValueError(f"column_mapping names missing columns: {sorted(unknown)}")
        frame = frame.rename(columns=column_mapping)
        # A supplied interaction table is directed unless explicitly declared otherwise.
        if "is_directed" not in frame:
            frame["is_directed"] = True
        frames["external"] = frame
        source_records.append({"provider": "external", "path": resource_file, "sha256": digest(content), "format": resource_format})

    for name, frame in frames.items():
        validate_endpoints(frame)
        validate_sign_representation(frame)
        normalize_consensus(frame)
        # NeKo concatenates provider tables with missing columns. Keep integer
        # evidence out of float inference there too (e.g. sparse references).
        integers = {column: object for column in frame if pd.api.types.is_integer_dtype(frame[column].dtype)}
        if integers:
            frames[name] = frame.astype(integers)
    # Validate against the combined, unfiltered endpoint set. Aggregation and
    # filters must never hide a collision or leave aliases with stale targets.
    aliases = validate_identities(frames)
    universe = Universe(frames, merge_effects=merge_effects, name="Prepared Universe")
    table = universe.interactions
    validate_endpoints(table)
    validate_identities({"combined": table})
    endpoints = set(table["source"]) | set(table["target"])

    def resolve(names):
        from neko.core.tools import normalize_phosphosite_identifier

        resolved = {aliases.get(name, aliases.get(normalize_phosphosite_identifier(name), name)) for name in names}
        if resolved - endpoints:
            raise ValueError("A Universe node filter contains unknown identifiers or aliases.")
        return resolved

    mask = pd.Series(True, index=table.index)
    known_effect = table["is_stimulation"] | table["is_inhibition"] | table["form_complex"]
    if filters.only_signed:
        mask &= known_effect
    if filters.include_nodes is not None:
        included = resolve(filters.include_nodes)
        mask &= table["source"].isin(included) & table["target"].isin(included)
    if filters.exclude_nodes is not None:
        excluded = resolve(filters.exclude_nodes)
        mask &= ~table["source"].isin(excluded) & ~table["target"].isin(excluded)
    table = table.loc[mask].copy()
    retain_identities(table, aliases)
    table.attrs.pop("mcp_universe", None)  # Never inherit a caller's server identity.
    # Count conflicting directed pairs even when resource rows stay unmerged.
    signs = table.groupby(["source", "target"])[["is_stimulation", "is_inhibition"]].any()
    unsigned = int((~known_effect.loc[mask]).sum())
    conflicts = int((signs["is_stimulation"] & signs["is_inhibition"]).sum())
    warnings = []
    if table.empty:
        warnings.append("The prepared Universe has no interactions.")
    if unsigned:
        warnings.append("Unsigned interactions are present; network only_signed=True excludes them.")
    if conflicts:
        warnings.append(
            "Opposing signs are present; resolve bimodal interactions before Boolean export."
            if merge_effects else
            "Opposing rows are present; use merge_effects=True to avoid NeKo's first-row sign choice."
        )

    universe_id = str(uuid4())
    table.attrs["database_name"] = f"Universe {universe_id}"
    payload = {
        "schema": SNAPSHOT_SCHEMA, "schema_version": "1.0",
        "nekomata_version": version("nekomata"), "universe_id": universe_id,
        "recipe": {"sources": source_records, "filters": filters.model_dump(), "merge_effects": merge_effects, "column_mapping": column_mapping},
        "columns": list(table.columns),
        "interactions": json_value(table.to_dict("records")),
        "attributes": json_value(table.attrs),
    }
    content = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(content) > MAX_RESOURCE_BYTES:
        raise ValueError("The normalized Universe snapshot exceeds 128 MiB; reduce the resource table first.")
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink():
        raise ValueError("Symlinked Universe directories are not supported.")
    path = safe_artifact_path(directory, f"{universe_id}.json")
    write_snapshot(path, content)
    return NeKoUniverseSummary(
        server="NeKo", session_id=session_id, universe_id=universe_id,
        node_count=len(set(table["source"]) | set(table["target"])),
        interaction_count=len(table), unsigned_count=unsigned,
        conflicting_count=conflicts, source_names=[r["provider"] for r in source_records],
        only_signed=filters.only_signed, merge_effects=merge_effects,
        filtered=any((filters.only_signed, filters.include_nodes is not None, filters.exclude_nodes is not None)),
        snapshot_file=str(path), sha256=digest(content), warnings=warnings,
    )


def universe_resources(summary: NeKoUniverseSummary) -> pd.DataFrame:
    """Read a fresh resource table, verifying the exact prepared snapshot."""
    content = read_file(summary.snapshot_file)
    if digest(content) != summary.sha256:
        raise ValueError("Universe snapshot digest changed; recreate the Universe from trusted inputs.")
    table = read_table(content, "json")
    validate_endpoints(table)
    validate_sign_representation(table)
    retain_identities(table, validate_identities({"snapshot": table}))
    normalize_consensus(table)
    table.attrs["database_name"] = f"Universe {summary.universe_id} (sha256:{summary.sha256})"
    table.attrs["mcp_universe"] = {
        "universe_id": summary.universe_id, "sha256": summary.sha256,
        "snapshot_file": summary.snapshot_file,
    }
    return table
