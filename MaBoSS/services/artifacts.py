"""Transactional publication helpers for MaBoSS artifact sets."""

import hashlib
import json
import logging
import os
import shutil
import tempfile
import uuid
from pathlib import Path

from mcp_biomodelling_servers.artifact_manager import safe_artifact_path
from mcp_biomodelling_servers.timestamps import utc_now

logger = logging.getLogger(__name__)


def publish_replacing_artifacts(
    staged: list[Path], artifact_dir: Path, *, import_record: Path,
) -> None:
    """Publish a staged conversion set, restoring old files on failure.

    The caller holds the session lease and keeps the staging directory alive
    until this returns. Backups are made before any destination is replaced;
    the immutable import event is linked last without overwriting history.
    """
    destinations = [safe_artifact_path(artifact_dir, path.name) for path in staged]
    backups = {}
    for source, destination in zip(staged, destinations, strict=True):
        if destination.exists():
            backup = source.with_name(source.name + ".backup")
            shutil.copyfile(destination, backup)
            backups[destination] = backup
    published = []
    try:
        for source, destination in zip(staged, destinations, strict=True):
            os.replace(source, destination)
            published.append(destination)
        link_artifact_without_overwrite(
            import_record, safe_artifact_path(artifact_dir, import_record.name),
        )
    except BaseException:
        for destination in reversed(published):
            if destination in backups:
                os.replace(backups[destination], destination)
            else:
                destination.unlink(missing_ok=True)
        raise


def require_unused_artifact_paths(paths: list[Path]) -> None:
    """Reject a handoff prefix when any destination already exists."""
    existing = [path for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing MaBoSS handoff artifacts: "
            + ", ".join(str(path) for path in existing)
            + ". Choose a different artifact_prefix."
        )


def link_artifact_without_overwrite(
    source: Path,
    destination: Path,
) -> None:
    """Atomically publish one complete temporary artifact if absent."""
    if not source.is_file():
        raise FileNotFoundError(
            f"Expected temporary handoff artifact was not created: {source}"
        )
    try:
        os.link(source, destination)
    except FileExistsError as exc:
        raise FileExistsError(
            "Refusing to overwrite a MaBoSS handoff artifact created "
            f"concurrently: {destination}"
        ) from exc


def rollback_artifacts(paths: list[Path]) -> None:
    """Best-effort cleanup for an incomplete multi-file handoff."""
    for path in reversed(paths):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning(
                "Could not roll back incomplete handoff artifact %s",
                path,
                exc_info=True,
            )



def _stable_node_columns(table, outputs):
    """One column per configured output node, in model order, zero when never active.

    pyMaBoSS leaves out output nodes never seen active and orders the rest by
    process hash seed, so the same run could write different files.
    """
    if outputs:
        extra = sorted(column for column in table.columns if column not in outputs)
        return table.reindex(columns=[*outputs, *extra], fill_value=0.0)
    return table[sorted(table.columns)]

def preserve_simulation_result(result, artifact_dir: Path, session_id: str, *,
                               model_revision: str | None = None, kind: str = "ordinary",
                               mutations: dict | None = None, configuration: dict | None = None) -> Path:
    """Preserve one file-backed PyMaBoSS run before its temporary files expire.

    All published names are flat and unique. The inventory is published last;
    the existing caller still owns the legacy final-row result.csv and response.
    This copies observed data without selecting a grid or validating science.
    """
    run_id = "run_" + uuid.uuid4().hex
    source_dir = Path(result._path)
    prefix = result.prefix
    if not isinstance(prefix, str) or not prefix or Path(prefix).name != prefix:
        raise ValueError("Invalid PyMaBoSS result prefix")
    if not source_dir.is_dir() or source_dir.is_symlink():
        raise ValueError("Invalid PyMaBoSS result directory")

    def source_file(value) -> Path:
        path = Path(value)
        if path.parent.resolve() != source_dir.resolve() or path.is_symlink():
            raise ValueError("PyMaBoSS result file is outside its run directory")
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    # Copy the exact inputs passed to the engine, not a later reserialization.
    sources = [("input.bnd", source_file(result._bnd)),
               ("input.cfg", source_file(result._cfg))]
    raw_files = [source_file(path) for path in sorted(source_dir.iterdir())
                 if path.name.startswith(prefix)]
    probability_file = source_file(result.get_probtraj_file())
    if probability_file.resolve() not in {path.resolve() for path in raw_files}:
        raise ValueError("Probability trajectory is missing from engine outputs")
    sources.extend(("engine." + path.name, path) for path in raw_files)
    published = []
    with tempfile.TemporaryDirectory(prefix=".maboss-run-", dir=artifact_dir) as temporary:
        staging = Path(temporary)
        inventory = []

        def record(name: str, role: str, source_name: str | None = None) -> None:
            path = staging / name
            entry = {"name": name, "role": role, "size_bytes": path.stat().st_size,
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            if source_name is not None:
                entry["source_name"] = source_name
            inventory.append(entry)

        for suffix, source in sources:
            name = run_id + "." + suffix
            shutil.copyfile(source, safe_artifact_path(staging, name))
            record(name, "engine_input" if suffix.startswith("input.") else "engine_output", source.name)

        states = result.get_states_probtraj()
        nodes = _stable_node_columns(result.get_nodes_probtraj(), (configuration or {}).get("outputs"))
        for suffix, table in (("states.csv", states), ("nodes.csv", nodes)):
            name = run_id + "." + suffix
            table.to_csv(safe_artifact_path(staging, name), index=True, index_label="Time")
            record(name, "state_probabilities" if suffix == "states.csv" else "node_marginals")
        manifest_name = run_id + ".json"
        manifest = {
            "server": "MaBoSS", "session_id": session_id, "run_id": run_id,
            "status": "complete", "model_revision": model_revision, "kind": kind,
            "mutations": mutations or {}, "configuration": configuration or {},
            "preserved_at": utc_now().isoformat(),
            "engine_result_prefix": prefix,
            "state_timepoints": states.index.tolist(),
            "node_timepoints": nodes.index.tolist(),
            "files": inventory,
        }
        safe_artifact_path(staging, manifest_name).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        names = [entry["name"] for entry in inventory] + [manifest_name]
        destinations = [safe_artifact_path(artifact_dir, name) for name in names]
        require_unused_artifact_paths(destinations)
        try:
            for name, destination in zip(names, destinations, strict=True):
                link_artifact_without_overwrite(staging / name, destination)
                published.append(destination)
        except Exception:
            rollback_artifacts(published)
            raise
    return safe_artifact_path(artifact_dir, manifest_name)
