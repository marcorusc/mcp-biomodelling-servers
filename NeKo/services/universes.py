"""Prepare resource tables through NeKo and retain portable, fixed snapshots."""

from __future__ import annotations

import hashlib
import io
import json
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
    if resource_format == "json":
        payload = json.loads(content)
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
        if columns is not None and (not isinstance(columns, list) or not all(isinstance(c, str) for c in columns)):
            raise ValueError("Universe columns must be an array of column names.")
        table = pd.DataFrame(payload["interactions"], columns=columns)
        table.attrs = attributes
        return table
    # Preserve accession strings, reference identifiers and explicit sign labels.
    return pd.read_csv(io.BytesIO(content), sep="\t" if resource_format == "tsv" else ",", dtype=str, keep_default_na=False)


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

    for frame in frames.values():
        validate_endpoints(frame)
    universe = Universe(frames, merge_effects=merge_effects, name="Prepared Universe")
    table = universe.interactions
    validate_endpoints(table)
    aliases = table.attrs.get("node_aliases", {})
    endpoints = set(table["source"]) | set(table["target"])

    def resolve(names):
        resolved = {name if name in endpoints else aliases.get(name, name) for name in names}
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
        warnings.append("Opposing signs are present; resolve bimodal interactions before Boolean export.")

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
    # Unique IDs and exclusive creation keep prior Universes unchanged.
    with path.open("xb") as stream:
        stream.write(content)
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
    table.attrs["database_name"] = f"Universe {summary.universe_id} (sha256:{summary.sha256})"
    table.attrs["mcp_universe"] = {
        "universe_id": summary.universe_id, "sha256": summary.sha256,
        "snapshot_file": summary.snapshot_file,
    }
    return table
