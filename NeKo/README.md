# NeKo MCP Server

The [Wave 2 integration guide](../docs/wave2-server-features.md) covers bounded
diagnostics and the coordinated lightweight-history API.

The NeKo server builds, curates, analyzes, and exports signalling networks
through the Model Context Protocol (MCP). It uses
[NeKo](https://github.com/sysbio-curie/Neko) to construct networks from curated
interaction databases or existing SIF files, and it preserves topology changes
in NeKo's native branching history.

The server is distributed in the
[`mcp-biomodelling-servers`](https://pypi.org/project/mcp-biomodelling-servers/)
Python package and communicates over stdio. A typed, integrity-protected
handoff connects a finished NeKo network to the MaBoSS MCP server.

## Installation and startup

Install all three bio-modelling servers:

```bash
python -m pip install mcp-biomodelling-servers
```

Start the installed NeKo server:

```bash
mcp-neko-server
```

Alternatively, run it in an isolated environment:

```bash
uvx --from mcp-biomodelling-servers mcp-neko-server
```

The branching history resource renders with the bundled PyGraphviz; no system
Graphviz is needed. See the [repository README](../README.md) for supported
Python versions, complete MCP client configuration, and source-checkout
instructions.

## Sessions and network state

Every modelling hypothesis should have its own NeKo session. Begin with
`create_session()`, retain the returned `session_id`, and pass it explicitly to
subsequent calls. A newly created session is not automatically selected as the
default; call `set_default_session()` if later calls should be allowed to omit
the ID.

```json
{
  "label": "TP53-MYC resistance network"
}
```

- `list_sessions` reports active in-memory sessions, network dimensions, the
  current default, and history-retention settings.
- `list_artifact_sessions` discovers exported files from current or previous
  server processes.
- `status` returns the node and interaction counts for one session.
- `reset_network` discards the current network while keeping the session and
  its settings.
- `delete_session` permanently removes the in-memory session.

`set_default_params()` stores completion defaults per session. Previews and
global completion reuse all defaults; `add_nodes(autoconnect=true)` reuses the
sign and consensus filters.

## Recommended workflow

Use this order for a database-backed network:

1. Call `create_session()` and retain its ID.
2. Optionally configure reusable connection settings with
   `set_default_params()`, or prepare resources with `create_universe()`.
3. Build the network with `create_network(...)`.
4. Resolve bimodal edges, which BNET export requires: `edit_interactions`
   (`operation='set_effect'`) with evidence where the sign matters, or
   `remove_bimodal_interactions()` to delete all remaining ones (this can
   disconnect the network). When appropriate, also call
   `remove_undefined_interactions()`.
5. Check connectivity with `analyze_connectivity()` (isolated nodes and the
   full component partition).
6. If repair is needed, call `preview_connection_impact()` before selecting a
   mutating connection strategy.
8. Inspect the resulting topology and evidence.
9. Use the history tools to compare the new state with earlier alternatives.
10. Export an integrity-protected MaBoSS handoff with
    `export_neko_handoff(...)`.

During iterative construction, prefer `verbosity="summary"`. Use `preview` or
`full` only when the actual nodes, interactions, paths, or evidence are needed.

## Building a network

`create_network()` keeps two convenient database shortcuts:

- `omnipath`, the default;
- `signor`.

For other providers or an externally prepared resource table, prepare a
Universe first and pass its `universe_id` instead of `database`.

Create a network from seed genes:

```json
{
  "list_of_initial_genes": ["EGFR", "KRAS", "TP53", "AKT1"],
  "database": "omnipath",
  "max_len": 2,
  "path_policy": "one_shortest",
  "reuse_policy": "discovered_paths",
  "only_signed": true,
  "consensus": true,
  "session_id": "SESSION_ID",
  "verbosity": "summary"
}
```

The construction parameters are:

| Parameter | Contract |
|---|---|
| `max_len` | Maximum path length, from 1 to 4 |
| `path_policy` | `one_shortest`, `all_shortest`, or `all_bounded` |
| `reuse_policy` | `none`, `discovered_paths`, or `induced_subgraph` |
| `only_signed` | Keep only signed interactions when true |
| `consensus` | Use the resource's own consensus sign flags when true; this does not universally imply multiple databases or higher confidence |
| `verbosity` | `summary`, `preview`, or `full` |

Construction may query an external biological database and can take several
minutes. The tool reports MCP progress while database resources and the
network are being prepared.

An existing SIF can be used instead:

```json
{
  "list_of_initial_genes": [],
  "sif_file": "/absolute/path/input.sif",
  "database": "omnipath",
  "session_id": "SESSION_ID",
  "verbosity": "summary"
}
```

If the server cannot read your file (a host that sandboxes each server), pass
the file's complete content as `sif_text` instead of `sif_file`. NeKo stores it
verbatim in the session artifact directory and records it as the import source.

Additional seed genes may be supplied together with `sif_file`. A call that
cannot complete successfully does not replace a valid network already stored
in the session.

## Prepared Universes

A Universe is the interaction resource available for mining; a network is the
model constructed from it. Prepare a Universe within an existing session:

```json
{
  "sources": [
    {"provider": "psp", "organism": "human"},
    {"provider": "phosphosignor", "representation": "phosphosite", "identifiers": "genesymbol"}
  ],
  "merge_effects": true,
  "session_id": "SESSION_ID"
}
```

Pass those arguments to `create_universe`. Supported providers are `omnipath`,
`signor`, `psp`, `phosphosignor`, and `huri`. Source options are passed to NeKo's
public loaders; options belonging to another provider are rejected. PSP accepts
`kinase_substrate` and `regulatory_sites` paths. SIGNOR and PhosphoSIGNOR accept
a local SIGNOR TSV as `path`. PhosphoSIGNOR also accepts `effect_scope`,
`include_scores` and a local `scores` path. Local file paths must be absolute.

PSP represents explicit phosphosites. PhosphoSIGNOR offers `activity` (default)
and `phosphosite` views. Align identifiers before combining resources; choosing
`identifiers="genesymbol"` aligns PhosphoSIGNOR's naming with PSP, without
performing cross-source isoform or residue renumbering. `merge_effects=false`
retains resource rows. Setting it to true invokes NeKo's evidence aggregation:
opposing signs remain bimodal and conflicting aliases are rejected.
When duplicate pairs remain unmerged, NeKo network construction can select the
first row's sign, so provider order can matter. Use `merge_effects=true` when
opposing rows should become bimodal; a conflicting-row summary warns about this.

For offline SIGNOR or PhosphoSIGNOR preparation, supply the local TSV with
`normalize_entities=false`. This skips entity-dictionary lookups and retains
original SIGNOR group IDs. Normalization defaults to true and can download
missing entity dictionaries even when the interaction TSV is local.

To bring an externally reduced or filtered resource table, use `resource_file`
instead of `sources`:

```json
{
  "resource_file": "/absolute/path/my_interactions.tsv",
  "resource_format": "tsv",
  "column_mapping": {"from": "source", "to": "target", "sign": "effect"},
  "session_id": "SESSION_ID"
}
```

TSV is the default format; CSV and JSON are also supported. Tables require
nonempty `source` and `target` identifiers. Use an `effect` column with NeKo
sign labels (such as `stimulation`, `inhibition`, `bimodal`, or `undefined`),
or explicit `is_stimulation`, `is_inhibition` and `form_complex` flags.
`is_directed` defaults to true for external tables. NeKo validates the sign
values. Additional evidence columns are retained in the normalized snapshot.
JSON uses an `interactions` array of records plus an optional `attributes`
object for `node_aliases`, `node_labels`, and other resource metadata; nested
evidence can be supplied in `resource_metadata`.

External CSV/TSV uses UTF-8 (an optional BOM is accepted), standard double-quote
escaping, and comma/tab delimiters respectively. Headers must be unique and
nonempty, including after column mapping. Every logical record must have exactly
the header's field count: `A,B,+,-` under `source,target,effect` is rejected.
An explicit empty optional field is valid; a missing field is not. Truly blank
records are ignored; whitespace-only records still require the correct width.
Quoted delimiters, multiline evidence, CRLF, leading zeros and literal `NA`
are preserved. Large evidence fields remain subject to the existing size limits.

JSON interaction records must be objects. Optional `columns` declares a unique
list of nonempty names; every key in every record must be declared. For example,
`columns=["source","target"]` with an `effect` field is rejected rather than
silently dropping the sign. Omit `columns` to retain the union of record keys,
or include all fields; sparse optional values and empty schema-bearing snapshots
remain supported. Duplicate JSON keys and nonfinite numbers are rejected.
Numeric reference identifiers retain integer precision; strings are recommended
when their spelling, including leading zeros, matters.

Aliases must resolve to canonical resource endpoints. Identity aliases are
allowed, and chains are flattened; cycles, absent targets, canonical-ID
redirection and conflicting normalized phosphosite names are rejected before
filtering or merging, including across providers. Thus `AliasA -> ID:A` is
valid, but `ID:A -> ID:C` is invalid if `ID:A` is itself an endpoint. Filters
and network operations use the same normalized aliases; mappings to nodes
removed by filtering are pruned. Repair ambiguous names explicitly in the
input and remove stale mappings from older filtered snapshots before reimport.

Use one sign representation per table: either `effect`, or the
`is_stimulation`/`is_inhibition`/`form_complex` flags. Combining these columns
is rejected before filtering or merging, even when a value is blank or null.
Textual false in Boolean flags means false, while an
`effect="false"` label means inhibition under NeKo's convention. Missing flags
are false. Consensus flags use the same Boolean normalization; requesting
consensus without supporting flags can exclude otherwise signed edges.

If the server cannot access a caller's file, pass its complete contents as
`resource_text`. Exactly one of `sources`, `resource_file`, and nonempty
`resource_text` is accepted. External files and normalized snapshots are limited
to 128 MiB; inline content to 1,048,576 characters.

Optional `filters` contains `only_signed`, `include_nodes`, and `exclude_nodes`.
Node lists resolve canonical endpoints or known resource aliases. `include_nodes`
retains only interactions with both endpoints selected; it can remove potential
path intermediates. These are resource filters, separate from later network
seeds and connection settings. Omitting filters preserves the full resource.
As in NeKo connection methods, `only_signed` excludes undefined effects and
retains complex-formation interactions and bimodal evidence.

`create_universe` returns its ID, dimensions, unsigned-interaction and
conflicting-pair counts, source/filter flags, snapshot path and SHA-256 digest.
`inspect_universe(universe_id=..., session_id=...)` returns the same compact
summary, with at most three short warnings and no rows or identifier lists.
The full preparation recipe is stored in the JSON snapshot.
Recipes and provider reports may include absolute input paths and original
metadata; review snapshots before sharing them. Server-owned Universe identity
is regenerated on import. Snapshot publication is atomic; failed preparation
does not register a Universe or replace the active network. Inspection returns
cached dimensions even if a snapshot is missing or changed; construction checks
the bytes and rejects missing or altered snapshots. Reimporting JSON creates a
new resource from supplied content, rather than verifying its historical digest.

Then call `create_network`:

```json
{
  "list_of_initial_genes": ["EGFR", "AKT1"],
  "universe_id": "UNIVERSE_ID",
  "session_id": "SESSION_ID",
  "consensus": false
}
```

Omit `database` when using `universe_id`; providing both is rejected. Omitting
both keeps the existing OmniPath default. Network construction verifies the
snapshot's digest and loads a fresh table. Subsequent connection tools mine
those fixed resources. The existing resource-specific `consensus` setting still
applies; externally prepared tables may not provide consensus flags.

Universe IDs belong to their session. Preparing another Universe does not
replace its network, and `reset_network` retains prepared Universes. Each ID
identifies a fixed snapshot. Network status includes the selected ID; its
database identity includes the snapshot digest, preserved in existing history
and exports. Snapshots live under the session's `universes/` directory and
survive `clean_generated_files`. To reuse one after restart or in another
session, call `create_universe(resource_file=SNAPSHOT_PATH,
resource_format="json", session_id=...)`. This also supports an external
preparation pipeline without requiring a separate MCP server.

### Phosphosite paths

For PSP versus PhosphoSIGNOR comparisons, prepare separate Universes. Configure
PhosphoSIGNOR with `representation="phosphosite"`, `identifiers="genesymbol"`,
and `effect_scope="activity"`: representation controls nodes, while effect scope
selects evidence. Using `"all"` can add edges and shorter alternative routes.

Build paths between phosphosite seeds before adding their parent proteins with
`add_nodes(autoconnect=True)` and the same sign/consensus settings. Inspect the
result because autoconnect can also add other resource-backed direct edges.

Currently `create_network` and `set_default_params` accept `max_len` from 1 to 4;
`apply_global_connection` accepts larger values, including 7. For a seed-only
start, create a network with one seed, add the others with `autoconnect=False`,
then apply `complete_connection` with an explicit length and path policy.
The [agent manual](guidance.py), available as `docs://neko/agent_manual` and
`neko_workflow_prompt`, contains the full reference recipe and policy-comparison
instructions. Undefined and bimodal effects can remain during inspection;
curate them separately for Boolean export.

## Editing and curating the topology

### Add or remove nodes and interactions

- `add_nodes` adds one or more genes in a single call and, by default,
  autoconnects resource-backed direct edges among current nodes, including the
  new genes (cheap; no multi-step search). Set `autoconnect=false` to skip.
- `remove_gene` removes a node and all incident edges.
- `remove_interaction` removes only the requested directed edge.

Inspect the current network before destructive edits:

```json
{
  "session_id": "SESSION_ID",
  "verbosity": "preview",
  "max_rows": 50
}
```

on `list_genes_and_interactions`.

Gene symbols should match the identifiers returned by the inspection tools.
`remove_interaction(node_A, node_B)` removes `node_A → node_B`; it does not
remove the reverse edge.

### Curate interaction signs

- `remove_bimodal_interactions` removes edges reported as both activating and
  inhibiting, with their references, and can disconnect the network. Prefer
  `edit_interactions` with evidence when an edge's sign matters.
- `remove_undefined_interactions` removes edges whose effect cannot be mapped
  to a Boolean activation or inhibition.

These operations simplify later BNET export but change the scientific
topology. Inspect the affected network and its history after applying them.

## Inspecting topology and evidence

The server offers both concise text and JSON-native structured results:

- `list_genes_and_interactions` returns node and directed-interaction records.
- `filter_interactions` filters by effect, source, or target without modifying
  the network.
- `find_paths` reports directed paths between two genes up to a bounded length.
- `get_references` returns literature evidence for interactions involving one
  or two genes.
- `status` reports the current dimensions.

For example, inspect inhibitory edges targeting apoptosis:

```json
{
  "effect": ["inhibition"],
  "target": "Apoptosis",
  "session_id": "SESSION_ID",
  "verbosity": "preview",
  "format": "markdown",
  "max_rows": 50
}
```

`filter_interactions(format="json")` changes the model-readable text format;
the tool's structured result remains available independently.

## Auditing and repairing connectivity

`analyze_connectivity()` reports isolated nodes—nodes with no incident
edges—together with the complete connected-component partition of the
network. Use it before a BNET or handoff export.

### Scout candidate changes

`preview_connection_impact()` evaluates possible repair directions without
changing the active network:

| Method | Result |
|---|---|
| `hubs` | Ranks high-degree genes that may help orient a repair |
| `relax_max_len` | Simulates increasing the stored maximum path length |
| `unsigned` | Simulates allowing unsigned interactions |

Example:

```json
{
  "method": "relax_max_len",
  "session_id": "SESSION_ID",
  "verbosity": "preview",
  "format": "markdown"
}
```

The simulation methods operate on a copy. Their predicted changes are not
committed to the session.

### Apply a selected strategy

See NeKo's concise
[connection-strategy guide](https://github.com/sysbio-curie/Neko/blob/development/docs_mkdocs/strategies/index.md)
to choose the topology and path/reuse policies that match the research question.

`bridge_components()` connects two explicit groups:

```json
{
  "comp_a": ["EGFR", "KRAS"],
  "comp_b": ["TP53", "BAX"],
  "max_len": 2,
  "mode": "OUT",
  "only_signed": true,
  "consensus": true,
  "session_id": "SESSION_ID"
}
```

`comp_a`/`comp_b` must be Gene Symbols (e.g. from a component's `nodes` list
in `analyze_connectivity()`'s output), never the numeric `component_id` that
`analyze_connectivity()` reports for each component - that ID is a report
label, not a valid gene name.

`mode` is `OUT`, `IN`, or `ALL`.

`connect_targeted_nodes()` supports:

- `connect_to_upstream_nodes`;
- `connect_subgroup`.

`apply_global_connection()` supports:

- `complete_connection`, with explicit `path_policy` and `reuse_policy`;
- `connect_network_radially`, with `direction="OUT"` or `"IN"`;
- `connect_as_atopo`, with `strategy_mode="radial"` or `"complete"` and an
  optional `outputs` list of gene symbols to anchor the topology. This
  strategy loops until the network is connected to every declared output, so
  its cost is open-ended on large networks.

The database-backed connection tools can be expensive — `complete_connection`
is O(N^2) over every node pair, and `connect_as_atopo` cost is open-ended.
Reinspect components and compare history states after every selected
strategy.

## Branching network history

NeKo automatically records snapshots for its supported topology-changing
operations. The MCP server exposes that native history directly, so undo,
redo, checkout, and comparison preserve the exact NeKo network states.

### List states

`list_network_history()` returns:

- the exact current state ID;
- retained state IDs;
- parent and child relationships;
- node and edge counts for every state;
- the configured retention limit.

State IDs are identifiers, not list positions. Always obtain them from
`list_network_history()` before navigation or comparison.

### Navigate

Use the single `navigate_network_history()` tool:

```json
{
  "action": "checkout",
  "state_id": 3,
  "session_id": "SESSION_ID"
}
```

The supported actions are:

| Action | `state_id` behavior |
|---|---|
| `undo` | Moves to the parent; `state_id` must be omitted |
| `redo` | Moves to a child; the ID may be omitted when there is one unambiguous child |
| `checkout` | Moves to the exact saved state; `state_id` is required |

Navigation does not delete other saved states. If an older state is checked
out and then modified, NeKo retains the previous future and records the new
topology on a separate branch.

### Compare without navigating

`compare_network_states(state_a, state_b)` reports added and removed nodes and
interactions without changing the currently checked-out state:

```json
{
  "state_a": 2,
  "state_b": 5,
  "session_id": "SESSION_ID"
}
```

### Configure retention

`set_network_history_limit(max_states)` sets the per-session policy:

- `null` keeps an unbounded history;
- an integer must be at least 2;
- a policy set before construction applies when a network is created;
- lowering the limit may immediately and irreversibly prune older snapshots.

Call `list_network_history()` before reducing the limit.

### Render the history

Read:

```text
neko://session/{session_id}/history
```

to obtain read-only HTML containing NeKo's inline SVG history diagram. This
resource does not change the checked-out state. The server renders NeKo's
history digraph with the bundled PyGraphviz rather than an external `dot`
executable; a rendering failure is returned as a resource error.

## Export and the MaBoSS handoff

### Standalone exports

`export_network(format="sif")` writes a standalone tab-separated interaction
network. `export_network(format="bnet")` writes a Boolean model for MaBoSS.

BNET export requires one connected network. It sanitizes names that are invalid
in Boolean rules and reports renamed nodes and duplicate rules removed after
identifier normalization. Use `list_bnet_files()` to inspect BNET artifacts in
the session.

### Verified NeKo-to-MaBoSS transfer

Prefer `export_neko_handoff()` when the next step is simulation in the MaBoSS
MCP server:

```json
{
  "biological_context": "EGFR-driven survival and apoptosis decision",
  "output_nodes": ["Apoptosis", "Proliferation"],
  "artifact_prefix": "egfr_decision_v1",
  "session_id": "SESSION_ID"
}
```

The handoff:

- requires a connected network and non-empty `biological_context`;
- writes a sanitized BNET and versioned JSON manifest;
- records exact Boolean nodes, declared outputs, node renames, removed
  duplicates, package versions, session provenance, and the current NeKo
  history state;
- protects both files with artifact integrity metadata;
- translates requested original NeKo output names to their exact sanitized
  BNET names; and
- refuses to overwrite an existing artifact pair.

Choose a new `artifact_prefix` for every retained handoff. `output_nodes` may
be omitted, but MaBoSS must then select a small output set before running a
simulation.

Pass the returned manifest path to MaBoSS `import_neko_handoff()`. A standalone
BNET path can instead be passed to MaBoSS `bnet_to_bnd_and_cfg()`, but that
route does not preserve the typed scientific context and provenance manifest.

If MaBoSS cannot read NeKo's files (a host that sandboxes each server), call
`export_handoff_bundle(manifest_path=...)` and pass the returned object to
`import_neko_handoff(handoff_bundle=...)` instead. See
[Hosts that sandbox each server](../README.md#hosts-that-sandbox-each-server).

## Tool reference

The server exposes 37 tools.

| Category | Tools |
|---|---|
| Sessions | `create_session`, `list_sessions`, `list_artifact_sessions`, `set_default_session`, `status`, `reset_network`, `delete_session` |
| Universe preparation | `create_universe`, `inspect_universe` |
| Construction and editing | `create_network`, `set_default_params`, `add_nodes`, `remove_gene`, `remove_interaction` |
| Curation | `edit_interactions`, `remove_bimodal_interactions`, `remove_undefined_interactions` |
| Inspection and evidence | `list_genes_and_interactions`, `filter_interactions`, `find_paths`, `get_references`, `analyze_connectivity`, `analyze_gene_set` |
| Connection strategies | `preview_connection_impact`, `bridge_components`, `connect_targeted_nodes`, `apply_global_connection` |
| Branching history | `list_network_history`, `navigate_network_history`, `compare_network_states`, `set_network_history_limit` |
| Export and artifacts | `export_network`, `export_neko_handoff`, `export_biomass_handoff`, `export_handoff_bundle`, `list_bnet_files`, `clean_generated_files` |

## Resources and prompt

| Name or URI | Content |
|---|---|
| `docs://neko/agent_manual` | Recommended agent workflow and operating rules |
| `neko://session/{session_id}/history` | Branching history as inline SVG HTML |
| `neko_workflow_prompt` | The operating manual as an MCP prompt |

## Structured output and errors

Inspection, session, history, export, and handoff tools return structured
JSON-native results in addition to concise model-readable text. This allows an
MCP host to consume exact nodes, interactions, state IDs, dimensions, paths,
provenance, and artifact metadata without parsing Markdown.

Invalid identifiers, missing prerequisites, unsupported strategies, failed
database operations, disconnected exports, and other modelling failures are
returned as MCP tool errors with recovery guidance. Correct the arguments or
perform the named prerequisite and retry in the same session.

## Artifact cleanup

`clean_generated_files(session_id=...)` deletes exported artifacts for the
selected session without resetting its in-memory network. It is destructive.
Retain any SIF, BNET, or handoff files needed for reproducibility before
calling it.

If both network state and artifacts should be discarded, clean the generated
files before calling `delete_session()`.

## Further reading

- [NeKo documentation](https://sysbio-curie.github.io/Neko/)
- [Exploring Network History in NeKo](https://sysbio-curie.github.io/Neko/tutorials/11_network_history/)
- [NeKo source](https://github.com/sysbio-curie/Neko)
- [MCP Python SDK v2 structured output](https://py.sdk.modelcontextprotocol.io/servers/structured-output/)
- [MCP Python SDK v2 resources](https://py.sdk.modelcontextprotocol.io/servers/resources/)


## Export an ODE-construction handoff

`export_biomass_handoff(biological_context, artifact_prefix="neko_to_biomass",
session_id=...)` writes a network JSON and integrity-protected
`neko-to-biomass` manifest. It preserves original node identifiers, stable edge
IDs, all references, and available mechanism/database/context columns. Duplicate
identical interactions merge their reference lists. Disconnected and unsigned
interactions remain available for evidence curation.

Import the manifest with BioMASS's `import_neko_handoff`. The calling agent then
reads literature and proposes reactions with evidence or explicit assumptions.
This export does not assign rate laws or kinetic parameters. The existing
`export_neko_handoff` continues to export Boolean models for MaBoSS.

Artifact storage uses the shared cache root or `MCP_BIOMODELLING_ARTIFACT_ROOT`,
with the `NeKo/<session_id>` namespace. Legacy package-local artifacts remain
listed with their location. See the root README's artifact storage section.

`create_network` accepts optional `parent_manifest` and `derived_from` for SIF
imports. A parent is a verified `.lineage.json` from a SIF export; an edited copy
requires `derived_from` to identify the intact parent SIF. SIF/BNET exports retain
source hashes in sibling `.lineage.json` files, independently of handoff approval.

## Evidence-backed interaction editing (Wave 2)

With the updated NeKo curation API, `edit_interactions` accepts up to 20 explicit
`add` or `set_effect` operations between existing nodes. Each operation requires
an effect, rationale, and publication evidence. PMIDs are optional when another
citation is supplied; missing references are never invented. Obtain the exact
network/state IDs from `status` and pass them with the session ID. A stale request,
ambiguous endpoint or conflicting addition fails without partial batch mutation.
The capability does not grant scientific authorization.

Inspection preserves manual origin and separates original evidence from edit
justification. Existing history tools expose bounded summaries and exact-state
detail resources. Use `export_network(format='history')` to save retained branches,
snapshots and explanations, then `Network.from_history(path)` to restore them.
Database identity reports the name used for construction only.

SIF/BNET exports and handoffs include verified history/provenance companions.
Keep the referenced files together and use the coordinated MCP package to read
new manifests. See [Wave 2 integration](../docs/wave2-neko-integration.md) for the
agreed API, compatibility table, source requirements and measured interface costs.
