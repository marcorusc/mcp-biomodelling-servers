# Changelog

## 2.7.1 (2026-12-27)

### Fixed

- NeKo `export_neko_handoff`, MaBoSS `import_neko_handoff` and
  `export_maboss_handoff`, and PhysiCell `import_maboss_handoff` no longer
  return an error after doing their work when the network was created from a
  SIF file. The MCP layer checked the result's compact manifest (2.7.0) for
  the ancestry bytes it leaves out. Result manifests now use a compact type;
  manifest files and imports still verify every byte.

### Documentation

- The 2.7.0 notes now say that MaBoSS `nodes.csv` columns follow the model's
  node order, which is what the server writes and what the run manifest's
  `configuration.outputs` lists. The files do not change.

## 2.7.0 (2026-12-24)

Fixes for problems found in recorded agent pipeline runs. Existing arguments
and result fields are unchanged; additions are optional.

### Added

- Exported-file summaries carry the file's `sha256`.
- NeKo and MaBoSS handoff exports list every file they wrote in
  `created_files`, including the `.lineage.json` sidecar.
- `create_session` on all four servers reports the server package and
  modelling library versions once. They are recorded in `session_meta.json`
  (BioMASS: `session_versions.json`); BioMASS `restore_session` returns
  `version_warnings` when the running versions differ.
- BioMASS `simulation.json` and `model_summary.json` record the solver method
  and tolerances and the biomass, numpy and scipy versions (files only, not
  tool results). Exported bundles pin numpy and scipy as well.
- BioMASS `configure_model`, `set_reactions`, `import_text` and
  `import_text_file` take an optional `expected_version` that rejects stale edits.
- BioMASS quantities accept `origin: "calibrated"`.
- PhysiCell `add_single_cell_rule` takes an optional `apply_to_dead`.
- A test compares tool description and schema sizes with a committed baseline.

### Fixed

- BioMASS accepts a condition with no assignment as a baseline (`pass`).
- MaBoSS run manifests report `$nb_mutable` as a resolved parameter in mutant runs.
- PhysiCell `create_session` and the simulation summary show the full session id.
- PhysiCell warns when every cycle transition rate of a cell type is zero.
- PhysiCell result descriptions say that `model_revision` in configuration
  results is the configuration hash, not the MaBoSS revision.
- MaBoSS removes its temporary `maboss-run-*` folders once a run's files are
  preserved, a result is replaced, or a session is closed or evicted.
- NeKo `find_paths` captures only its own output when tools run concurrently.
- BioMASS generated code assigns each parameter and initial value once.
- PhysiCell drops the library's placeholder `substrate` once a real substrate
  is added and nothing refers to it.
- PhysiCell writes one enabled ruleset per rules file when it is exported again.
- Handoff tool results no longer repeat ancestry blob contents inline; the
  manifest files keep them.

### Changed

Exported files can differ byte for byte from 2.6.0, so hashes change:

- NeKo BNET rules are sorted by target and every line ends with a newline.
- MaBoSS `nodes.csv` has one column per output node in the model's node
  order (corrected in 2.7.1; this line first said "configured order"), zero
  when never active; engine input files end with a newline;
  handoff output nodes keep the order the caller gave.
- PhysiCell XML names version 1.14.2, lists adhesion affinities for every
  cell type instead of `default`, and writes the PhysiBoSS output link
  steepness (10) explicitly; rules CSV files use LF line endings.
- When the default session is closed or evicted, calls without `session_id`
  fail with a clear error instead of switching to another session's model.

## 2.6.0 (2026-12-21)

### Fixed

- Reject external tables combining `effect` with sign-flag columns before
  NeKo can discard explicit flags. Use one sign representation per table.
- Offline SIGNOR tests use deterministic entity dictionaries and an isolated
  cache while retaining the network-access guard.
- Codex marketplace plugin sources resolve relative to the checkout, so forks
  and branches install their own plugin files.
- NeKo validates the complete resource identity space before filtering or
  aggregation and on verified snapshot loads. Canonical-ID alias collisions,
  cycles, missing targets and conflicting phosphosite spellings are rejected;
  valid chains are resolved consistently and filtered-out mappings removed.
- External CSV/TSV rejects duplicate/empty headers, malformed quotes and wrong
  record widths before pandas inference. JSON rejects undeclared record keys,
  malformed records, duplicate columns/object keys and nonfinite constants.
  Sparse numeric references retain integer precision and nested evidence.
- Normalize consensus flags with NeKo's Boolean parser so textual `false`
  cannot become positive consensus evidence. Publish Universe snapshots
  atomically and discard caller-supplied server identity attributes on import.
- Clarify that unmerged duplicate pairs can use NeKo's first-row sign choice;
  summaries recommend explicit evidence aggregation when signs oppose.

### Added

- SIGNOR and PhosphoSIGNOR accept `normalize_entities=false` with a local TSV
  to skip entity-dictionary lookups and preserve original SIGNOR group IDs.
  The default normalization remains enabled and may download missing dictionaries.
- NeKo `create_universe` prepares reusable interaction resources from OmniPath,
  SIGNOR, PSP, PhosphoSIGNOR, HuRI, or external TSV/CSV/JSON tables. It supports
  column mapping, explicit node/sign filters, and NeKo's native evidence
  combination policy. JSON snapshots preserve nested evidence, aliases, source
  file digests, and preparation settings.
- NeKo `inspect_universe` returns only dimensions, source/filter flags, snapshot
  identity and bounded warnings. `create_network(universe_id=...)` mines a
  verified snapshot in the same session; subsequent connection tools retain
  those resources. Network status reports the selected Universe ID, and its
  database identity records the snapshot digest in existing network history.

### Changed

- NeKo tool hints and the agent manual explain phosphosite seed paths followed
  by parent-protein effects, separate PSP/PhosphoSIGNOR comparison Universes,
  and the supported seven-edge search route through `apply_global_connection`.
  Existing path-length limits remain unchanged.
- Raise the supported dependency baseline to NeKo 1.11.0, BioMASS 0.15.0,
  pyMaBoSS 0.8.17, cMaBoSS 1.0.0b34, and MCP SDK 2.3.0. PhysiCell-settings
  0.6.3 and PyGraphviz 2.0.4 remain the current supported releases.
- Pin all four modelling libraries, the MaBoSS engine, MCP SDK and PyGraphviz
  in the CI compatibility baseline, and align version checks and documentation.
- BioMASS retains Text2Model's default `match` engine and the existing
  supported authoring subset.

## 2.5.2 (2026-10-28)

A patch release that makes the typed handoffs work on hosts that give each MCP
server a private filesystem, such as Claude Science, and lets agents pass model
files as text. It adds `export_handoff_bundle` and optional `handoff_bundle`,
`sif_text` and `bnet_text` arguments. Handoff manifest versions, path-based
calls, scientific defaults and engine behaviour are unchanged from 2.5.1.

### Fixed

- Typed handoffs now work on hosts that give each MCP server a private
  filesystem, such as Claude Science (every server runs in its own sandbox).
  Before, every `import_*_handoff` call failed with "Handoff manifest does not
  exist", because the consumer could not read the producer's files.

### Added

- `export_handoff_bundle(manifest_path)` on NeKo and MaBoSS (read-only). It
  returns one JSON object holding a handoff manifest and every file it
  references, transitively, gzip-compressed and keyed by SHA-256. It reads
  only files on disk, so it works after the exporting session has ended.
- An optional `handoff_bundle` argument on MaBoSS and BioMASS
  `import_neko_handoff` and PhysiCell `import_maboss_handoff`, used instead of
  `manifest_path`. Pass exactly one of the two. The importer verifies every
  digest, stores the files under `<artifact root>/handoff-blobs/<sha256>/`, and
  runs the normal import. Manifests are not rewritten: digests, recorded paths,
  lineage and handoff versions are the same as with a path import.
- Missing-manifest and missing-artifact errors now name the bundle route.
- `bnet_to_bnd_and_cfg`, `build_simulation` and MaBoSS `import_neko_handoff`
  warn when the loaded settings make a heavy workload (nodes × `max_time` ×
  `sample_count` / `thread_count` above 10⁸), such as pyMaBoSS's BNET defaults
  (`max_time = 1000`, `sample_count = 10000`) on a mid-sized network. The
  warning names `update_maboss_parameters(parameters={...})` as the fix,
  because such runs can outlast a client's tool timeout.
- `sif_text` on NeKo `create_network` and `bnet_text` on MaBoSS
  `bnet_to_bnd_and_cfg`: complete file content, used instead of `sif_file` or
  `bnet_path` when the server cannot read the caller's files. The text is
  stored verbatim under a content-addressed name in the session artifact
  directory and recorded as the import source. Missing-path errors name these
  arguments.
- `export_biomass_handoff` text now includes the manifest path, so clients
  that only read text content can pass it on. Both NeKo handoff exports name
  `export_handoff_bundle` in their next-step hint.
- The NeKo "generated multiple BNET models" error now explains the cause: one
  model per sign assignment of bimodal interactions (2^n). It lists those
  interactions and names `edit_interactions` and `remove_bimodal_interactions`.
  The export still refuses to pick a sign arbitrarily.

### Changed

- CI now tests against `nekomata` 1.10.3. The supported range stays
  `nekomata>=1.10.2,<2`.
- `manifest_path` on the three import tools and `bnet_path` on MaBoSS
  `bnet_to_bnd_and_cfg` are no longer required in the input schema, since
  `handoff_bundle` or `bnet_text` can replace them. Path-based calls behave as
  before.
- NeKo guidance and the BNET export error now recommend resolving bimodal
  interactions with `edit_interactions` first. `remove_bimodal_interactions`
  is described as deleting edges and their references, which can disconnect
  the network.

## 2.5.1 (2026-10-22)

A patch release: documentation corrections, the agent plugins in a tagged
release, startup fixes, and fixes for two 2.5.0 bugs (BioMASS artifact
integrity under the default artifact root, and MaBoSS plotting on machines
with a display). Tools, schemas, handoff versions, scientific defaults and
engine behaviour are unchanged from 2.5.0.

### Added

- `--help` and `--version` on all four console entry points
  (`mcp-neko-server`, `mcp-maboss-server`, `mcp-physicell-server`,
  `mcp-biomass-server`). Both print and exit without starting the server or
  importing a modelling backend. Without them, a server starts exactly as
  before, ignoring any other arguments.
- The Claude Code, Codex and Agent Plugins 1.0 plugins under `plugins/` are
  part of a tagged release for the first time, pinned to
  `mcp-biomodelling-servers==2.5.1`.

### Fixed

- NeKo no longer contacts omnipathdb.org while starting. Importing `nekomata`
  imports the `omnipath` client, which downloads its query definitions at import
  time; offline, this logged a `urllib3` `TimeoutError` traceback. The server
  now imports `nekomata` on the first tool call that needs it, so `initialize`
  and `tools/list` are quiet and need no network. The first such call takes a
  few seconds longer.
- NeKo no longer creates `pypath_log/` in the working directory (for plugins,
  that directory is the plugin cache). The `mcp-neko-server` entry point now
  sends pypath's session log to `<artifact root>/logs/pypath/`, one file per
  process. Set `PYPATH_LOG` to a file path to choose another location.
- BioMASS lists, seals, exports and cleans its artifacts again under the
  default artifact root. 2.5.0 moved that root to
  `~/.cache/mcp-biomodelling/artifacts/`, and BioMASS skipped every file whose
  absolute path contained a `.cache` directory, a filter meant only for the
  matplotlib cache inside each artifact tree. Under the default root, tools
  therefore reported no files, revision integrity inventories were empty (so
  tampering went undetected), export bundles held no model artifacts and
  cleanup reported zero removals. Revisions generated by 2.5.0 under the
  default root carry an empty inventory and now fail verification with a
  request to regenerate the model.
- The MaBoSS server always renders plots with matplotlib's off-screen `Agg`
  backend. When a display was available, matplotlib could pick a GUI backend,
  and `visualize_network_trajectories`, which draws in a worker thread, could
  abort the whole server process (observed with TkAgg under WSLg).
- MaBoSS `run_simulation` now points clients to
  `get_simulation_result(run_id=...)`, using the `run_id` it returns, instead of
  the `maboss://session/{id}/result` resource, which clients without MCP
  resource support (such as background subagents) cannot read. The
  `load_simulation` and NeKo `compare_network_states` descriptions now mention
  tool alternatives too.

### Documentation

- README: rewrote the installation section for 2.5.x (it still recommended
  2.3.0 with `nekomata` 1.10.1), documented that `cmaboss` is only published
  as `1.0.0b*` pre-releases, explained that a plugin's server is shared by the
  whole client session, and listed the plugin manifests in the release steps.
- Corrected the handoff and source-lineage schema versions in the README and
  `docs/boolean-lineage-v2.md` to match what the code writes.
- Marked `docs/wave2-server-features.md` as a dated record and corrected its
  CI-pin and runtime-dependency statements.

This file starts at 2.5.1; for earlier releases, see the `v*` Git tags.
