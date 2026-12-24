"""Locked session state with durable snapshots and explicit retirement."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock

from mcp_biomodelling_servers.artifact_manager import (
    artifact_base,
    get_artifact_dir,
    write_session_meta,
)
from mcp_biomodelling_servers.versions import package_versions

from .outputs import ModelDocument

VERSIONS_FILENAME = "session_versions.json"


def _read_versions(directory: Path) -> dict[str, str] | None:
    path = directory / VERSIONS_FILENAME
    if path.is_symlink() or not path.is_file():
        return None
    try:
        recorded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(recorded, dict):
        return None
    return {str(k): str(v) for k, v in recorded.items()}


@dataclass
class BioMASSSession:
    session_id: str
    document: ModelDocument = field(default_factory=ModelDocument)
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    lock: RLock = field(default_factory=RLock, repr=False)
    recorded_versions: dict[str, str] | None = None


class BioMASSSessionManager:
    def __init__(self, root: Path, max_sessions: int = 15):
        self.root = root
        self.max_sessions = max_sessions
        self.sessions: dict[str, BioMASSSession] = {}
        self.default: str | None = None
        self.retired_default: str | None = None
        self.lock = RLock()

    def directory(self, sid: str) -> Path:
        path = artifact_base(self.root) / sid
        if path.is_symlink() or artifact_base(self.root).is_symlink():
            raise ValueError("Symlinked artifact directories are not supported.")
        path.resolve().relative_to(artifact_base(self.root).resolve())
        return get_artifact_dir(self.root, sid)

    def create(
        self, label: str | None = None, set_as_default: bool = True
    ) -> BioMASSSession:
        with self.lock:
            if len(self.sessions) >= self.max_sessions:
                raise RuntimeError(
                    "Session limit reached. Close an idle session before creating another."
                )
            sess = BioMASSSession(str(uuid.uuid4()))
            self.directory(sess.session_id)
            write_session_meta(
                self.root, sess.session_id, server_name="BioMASS", label=label
            )
            # Its own file: BioMASS 2.6.0 rejects unknown keys in session_meta.json.
            (self.directory(sess.session_id) / VERSIONS_FILENAME).write_text(
                json.dumps(package_versions("BioMASS"), indent=2), encoding="utf-8"
            )
            self.save(sess, sess.document)
            self.sessions[sess.session_id] = sess
            if set_as_default or self.default is None:
                self.default = sess.session_id
                self.retired_default = None
            return sess

    @contextmanager
    def use(self, sid: str | None):
        with self.lock:
            if not sid and self.default is None and self.retired_default is not None:
                raise ValueError(
                    f"The default BioMASS session {self.retired_default} was closed. "
                    "Pass session_id, or create or restore a session."
                )
            sid = sid or self.default
            if sid not in self.sessions:
                raise ValueError(
                    "Unknown or closed BioMASS session. Create or restore a session first."
                )
            sess = self.sessions[sid]
        with sess.lock:
            with self.lock:
                if self.sessions.get(sid) is not sess:
                    raise ValueError(
                        "Session was closed while waiting for an operation."
                    )
            sess.last_accessed = time.time()
            yield sess

    def save(self, sess: BioMASSSession, document: ModelDocument) -> None:
        directory = self.directory(sess.session_id)
        temporary = directory / "session.json.tmp"
        if temporary.is_symlink() or (directory / "session.json").is_symlink():
            raise ValueError("Symlinked session snapshots are not supported.")
        temporary.write_text(document.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(directory / "session.json")
        sess.document = document

    def close(self, sid: str | None) -> str:
        with self.use(sid) as sess:
            with self.lock:
                del self.sessions[sess.session_id]
                if self.default == sess.session_id:
                    # Never fall back to another session's model.
                    self.default = None
                    self.retired_default = sess.session_id if self.sessions else None
            return sess.session_id

    def restore(self, sid: str) -> BioMASSSession:
        if str(uuid.UUID(sid)) != sid:
            raise ValueError("Restore requires a complete session UUID.")
        with self.lock:
            if sid in self.sessions:
                raise ValueError("Session is already active.")
            if len(self.sessions) >= self.max_sessions:
                raise RuntimeError("Session limit reached.")
            directory = artifact_base(self.root) / sid
            if directory.is_symlink() or artifact_base(self.root).is_symlink():
                raise ValueError("Symlinked artifact directories are not supported.")
            if any(
                (directory / name).is_symlink()
                for name in ("session_meta.json", "session.json")
            ):
                raise ValueError("Symlinked session snapshots are not supported.")
            metadata = json.loads((directory / "session_meta.json").read_text())
            if metadata.get("server") != "BioMASS":
                raise ValueError("Not a BioMASS artifact session.")
            document = ModelDocument.model_validate_json(
                (directory / "session.json").read_bytes()
            )
            sess = BioMASSSession(sid, document, recorded_versions=_read_versions(directory))
            self.sessions[sid] = sess
            self.default = sid
            self.retired_default = None
            return sess


session_manager = BioMASSSessionManager(Path(__file__).parent)
