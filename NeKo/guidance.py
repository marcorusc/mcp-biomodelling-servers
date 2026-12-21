"""User-facing server instructions and workflow guidance for NeKo."""

NEKO_SERVER_INSTRUCTIONS = (
    "Create a session before building a signalling network, and pass "
    "`session_id` explicitly when working with multiple networks. Run "
    "`preview_connection_impact()` before applying expensive connection "
    "strategies, inspect network history after topology changes, and prefer "
    "`verbosity='summary'` during iterative work. Export with `format='bnet'` "
    "for a standalone Boolean file, or use `export_neko_handoff` to preserve "
    "typed MaBoSS provenance. Read `docs://neko/agent_manual` or use "
    "`neko_workflow_prompt` for the complete workflow."
    " Use edit_interactions only for explicitly authorized, cited add/set_effect "
    "changes between existing nodes. Get expected network/state IDs from status. "
    "Editing and history navigation do not approve or export a handoff."
    " For custom resources, prepare a Universe with create_universe, check its "
    "dimensions with inspect_universe, then pass universe_id to create_network."
)


NEKO_AGENT_MANUAL = """
# NeKo to MaBoSS Workflow Manual

## 1. Recommended Execution Order
1. **Initialize:** `create_session()` -> `set_default_params(max_len=2,
   path_policy='one_shortest', reuse_policy='discovered_paths',
   only_signed=True, consensus=True)`
2. **Build:** `create_network([...list_of_initial_genes...], database='omnipath')`.
   To start from a SIF this server cannot read, pass its content as `sif_text`.
3. **Curate for Boolean export:** retain undefined and bimodal effects while
   inspecting topology. Before BNET export, resolve bimodal edges. Use
   `edit_interactions(operation='set_effect')` with evidence where the sign
   matters; `remove_bimodal_interactions()` deletes all remaining ones and can
   disconnect the network. Then `remove_undefined_interactions()`.
4. **Audit Connectivity:** `analyze_connectivity()` reports both isolated
   (0-edge) nodes and the full connected-component partition in one call.
   - *If disconnected:* `preview_connection_impact()` -> Apply a connection tool
     (see the cost guide below before choosing one).
   - *If validating a requested gene specification:* call
     `analyze_gene_set(genes=[...])` to distinguish the requested-gene induced
     subgraph from connectivity supplied by added intermediates.
5. **Inspect history:** `list_network_history()` after topology changes. Use
   `compare_network_states(state_a, state_b)` before deciding whether to
   `navigate_network_history(action='checkout', state_id=...)`.
6. **Inspect network:** `list_genes_and_interactions(verbosity='preview')`
7. **Export:** Use `export_neko_handoff(biological_context=...,
   output_nodes=[...])` for a typed MaBoSS transfer. Use
   `export_network(format='bnet')` only when a standalone BNET is sufficient.

## 2. Tool Categories
* **Sessions:** `create_session`, `list_sessions`, `set_default_session`, `delete_session`, `status`, `reset_network`
* **Construction:** `create_network`, `add_nodes` (batch add, optional cheap
  direct-neighbour autoconnect), `remove_gene`, `remove_interaction`
* **Universes:** `create_universe`, `inspect_universe`
* **Connectivity diagnostics:** `analyze_connectivity` (isolated nodes + full
  component partition), `analyze_gene_set` (requested-gene resolution,
  internal/boundary edges, and induced components),
  `preview_connection_impact` (non-mutating scout: hub ranking or a simulated
  parameter-relaxation preview)
* **Connection strategies:** `connect_targeted_nodes` (integrate specific
  nodes), `bridge_components` (connect group A <-> group B),
  `apply_global_connection` (whole-network closure)
  - See https://github.com/sysbio-curie/Neko/blob/development/docs_mkdocs/strategies/index.md
    for the concise strategy and path/reuse policy semantics.
* **Inspection:** `list_genes_and_interactions`, `find_paths`, `get_references`, `filter_interactions`
* **Manual curation:** `edit_interactions(edits, expected_network_id,
  expected_state_id, session_id)` accepts at most 20 explicit `add`/`set_effect`
  operations with existing source/target, effect, rationale, and evidence
  (`summary`, optional `pmids`, optional `citations`; at least one citation or
  PMID). Missing PMIDs stay empty. Evidence does not grant scientific approval.
  Inspect `status` before editing. Conflicts, ambiguous identifiers, missing
  endpoints, and stale state/network identity fail without partial batch edits.
  A no-op does not append evidence. Changed responses return canonical endpoints
  and a state resource URI containing the full before/after provenance.
* **History:** `list_network_history`, `navigate_network_history`, `compare_network_states`, `set_network_history_limit`
  History listings accept `offset`/`limit`; comparisons accept `limit`. Read the
  returned state URIs for full records, or `export_network(format='history')`
  for durable, reloadable retained history. Missing attribution and pruning gaps
  remain explicit. Database names describe construction, not every edge's origin.
* **Handoff:** `export_neko_handoff` records exact sanitized Boolean nodes,
  declared outputs, package versions, history state, and artifact digests.

## Prepared Universes
The existing database shortcuts remain available. To choose other resources,
call create_universe with sources=[{"provider": "psp"}] or a list of providers
(omnipath, signor, psp, phosphosignor, huri). PhosphoSIGNOR supports activity
and phosphosite representations; use identifiers='genesymbol' when aligning
with PSP. Set merge_effects=true only after aligning endpoint naming; NeKo
preserves conflicting signs and rejects ambiguous aliases.
With unmerged duplicate pairs, NeKo can select the first row's sign during
network construction; use merge_effects=true to combine opposing rows as bimodal.

For offline SIGNOR/PhosphoSIGNOR preparation, use a local path with
normalize_entities=false to skip dictionary lookups and retain raw SIGNOR group
IDs. The default true may download missing dictionaries even with a local TSV.

Alternatively pass resource_file (absolute path) or resource_text, with
resource_format='tsv', 'csv', or 'json'. Map external column names with
column_mapping; tables need source and target plus effect or sign flags.
JSON can preserve nested evidence and attributes such as node_aliases.
Each returned snapshot_file is a reusable JSON input, including after restart
or in another session. Universe IDs belong to their creating session.

inspect_universe returns dimensions, source/filter flags and at most three
short warnings, without rows or node lists. Pass its universe_id to
create_network in the same session, omitting database. Later connection tools
mine that fixed snapshot. Creating another Universe does not change the
network. Resource include_nodes/exclude_nodes filters act before path searches;
include_nodes restricts both endpoints and removes other possible intermediates.
For externally prepared tables without resource consensus flags, use
consensus=false during network construction when appropriate.

External CSV/TSV requires unique nonempty headers and exactly matching record
widths; quoted multiline fields and explicit empty optional fields are valid.
Blank records are skipped. JSON records must be objects; if columns is supplied,
declare every field in every record. Duplicate JSON keys are rejected.
Aliases cannot redirect canonical endpoints, cycle, or target absent nodes;
valid chains are flattened and filtered-out mappings pruned. These checks run
before filtering/merging. Fix ambiguous inputs explicitly, including stale
aliases in older filtered snapshots. Use either effect labels or
is_stimulation/is_inhibition/form_complex flags per table; mixed columns are
rejected even if values are blank or null. Consensus flags are parsed as Booleans.
inspect_universe returns cached metadata; construction verifies bytes.

## Phosphosite path recipe
Keep phosphosites (SHC1_Y427) distinct from their parent proteins (SHC1).
Build paths between the requested seeds first, then add terminal site-to-parent
effects. Including parents as initial seeds changes the path search.

For a PSP versus PhosphoSIGNOR comparison, create separate Universes:
* PSP: sources=[{"provider": "psp"}].
* PhosphoSIGNOR: sources=[{"provider": "phosphosignor",
  "representation": "phosphosite", "identifiers": "genesymbol",
  "effect_scope": "activity"}].

representation controls node structure; effect_scope selects qualifying
evidence. effect_scope='all' can add edges and shorter alternative routes.
Use inspect_universe for dimensions without retrieving interaction tables.

Reference seeds: EGFR, SHC1_Y427, PTPN11_Y542. Search with one_shortest,
max_len=7, reuse_policy='discovered_paths', only_signed=False, consensus=False.
The current API caps create_network and set_default_params at four edges;
apply_global_connection accepts seven. To avoid an earlier seed-path search,
use this sequence (pass session_id on every call):

```python
create_network(list_of_initial_genes=['EGFR'], universe_id=universe_id,
               max_len=1, only_signed=False, consensus=False)
add_nodes(genes=['SHC1_Y427', 'PTPN11_Y542'], autoconnect=False)
status()  # Record the seed-only state_id for policy comparisons.
preview_connection_impact()
apply_global_connection(strategy='complete_connection', max_len=7,
                        path_policy='one_shortest',
                        reuse_policy='discovered_paths',
                        only_signed=False, consensus=False)
parents = ['SHC1', 'PTPN11']  # PSP; use ['SHC1'] for PhosphoSIGNOR.
add_nodes(genes=parents, autoconnect=True, only_signed=False, consensus=False)
list_genes_and_interactions(verbosity='preview')
```

The parent lists above belong to this reference example; choose them for the
requested display and verify available site effects. Autoconnect retrieves
resource-backed direct interactions and may add other edges among current
nodes. The seven-edge bound applies to path construction before this completion.

Use all_shortest only when equally short alternatives are requested. To compare
policies, restore the recorded seed-only state with
navigate_network_history(action='checkout', state_id=...) before each search:
complete_connection uses all current nodes, including added intermediates.
one_shortest selects one route per search, but combined routes and direct-edge
completion can still produce alternative paths in the final graph. Retain
undefined and bimodal effects for inspection; resolve them separately for
Boolean export.

## 3. Connection Strategy Cost Guide
Choose the cheapest strategy that can plausibly close the gap; escalate only
if it fails. All costs assume seed/group sizes of a few dozen genes.

| Tool | Strategy | Cardinality | Relative cost | Notes |
|---|---|---|---|---|
| `add_nodes` | `autoconnect=True` | current nodes, including new nodes | Very low | Resource-backed direct edges only (equivalent to maxlen=1); no multi-step path search |
| `connect_targeted_nodes` | `connect_to_upstream_nodes` | specific node(s) | Low, bounded by `depth` | Cascades upstream from the given nodes only |
| `connect_targeted_nodes` | `connect_subgroup` | one node list | Moderate, ~O(pairs in group) | Pairwise path search within the group only |
| `bridge_components` | `connect_component` (A, B) | group A <-> group B | Moderate-high | Also silently runs `connect_subgroup` on every node NOT in A or B as a side effect |
| `apply_global_connection` | `connect_network_radially` | whole network | Moderate-high, bounded by `max_len` hops | Expands outward/inward from existing seed nodes only, not all pairs |
| `apply_global_connection` | `connect_as_atopo` | whole network, output-anchored | High, open-ended | Runs `connect_network_radially` or `complete_connection` first, then loops upstream search until the network is fully connected - the loop is not bounded by `max_len` alone |
| `apply_global_connection` | `complete_connection` | whole network | **Highest - O(N^2) over every node pair** | Searches paths between every pair of nodes in the network; this is almost certainly the cause of a network exploding in size (e.g. `max_len=2` with 20+ seed genes producing hundreds of edges) |

**Large-network warning:** before calling `complete_connection` or
`connect_as_atopo`, check the current node count (via `status()`). Above
roughly 50 nodes, prefer `connect_targeted_nodes` or `bridge_components` to
close specific gaps instead, or run `preview_connection_impact()` first to see
the predicted edge-count delta without committing.

## 4. Critical Operating Rules
* **Session First:** Always call `create_session` before `create_network`.
* **Scout Before You Shoot:** Always run `preview_connection_impact()` before
  heavy connection tools, and check the cost guide above.
* **Output Names:** Handoff output nodes may use original NeKo names; export
  translates renamed symbols to the exact names stored in the sanitized BNET.
  If outputs are omitted, MaBoSS must select a small output set before running.
* **Token Frugality:** In iterative loops, ALWAYS use `verbosity='summary'`.
"""


NEKO_AGENT_MANUAL += """

## ODE construction with BioMASS
For an ODE model, use export_biomass_handoff with the biological context, then
BioMASS.import_neko_handoff. This preserves complete references and available
mechanism metadata, including disconnected and unsigned interactions. Read the
papers with the calling agent's literature tools and record evidence or explicit
assumptions in BioMASS. A signed edge does not uniquely determine a biochemical
reaction or kinetic law. Existing export_neko_handoff remains the MaBoSS route.

## Sandboxed consumers
If the consuming server cannot read NeKo's files (it reports that the manifest
does not exist), call export_handoff_bundle(manifest_path) here and pass the
returned object unchanged as handoff_bundle to the consumer's import tool.
"""
NEKO_SERVER_INSTRUCTIONS += (
    " For ODE construction, use export_biomass_handoff to preserve references "
    "and available mechanisms for BioMASS evidence-backed reaction authoring."
)
