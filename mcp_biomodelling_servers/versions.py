"""Versions of the server package and the modelling libraries it drives."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from mcp_biomodelling_servers import __version__

# Distribution names whose versions decide each server's modelling results.
SERVER_LIBRARIES = {
    "NeKo": ("nekomata",),
    "MaBoSS": ("maboss", "cmaboss"),
    "PhysiCell": ("physicell-settings",),
    "BioMASS": ("biomass",),
}


def package_versions(server: str) -> dict[str, str]:
    """Return the server package version and its modelling library versions."""
    versions = {"mcp-biomodelling-servers": __version__}
    for name in SERVER_LIBRARIES[server]:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def versions_line(versions: dict[str, str]) -> str:
    """One short line for a session-start result."""
    return "Versions: " + ", ".join(f"{name} {value}" for name, value in versions.items())


def version_changes(recorded: dict[str, str] | None, current: dict[str, str]) -> list[str]:
    """Describe each package whose recorded version differs from the running one."""
    if not recorded:
        return []
    return [
        f"{name} was {recorded[name]} when this session was created and is {current[name]} now"
        for name in current
        if name in recorded and recorded[name] != current[name]
    ]
