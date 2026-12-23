# Asset Manager Module Guide

`robo_orchard_sim/asset_manager/` turns an asset library into searchable
metadata, reproducible samples, and typed object specifications. It also
validates asset splits, snapshots, and articulated-operation metadata used by
benchmark construction and evaluation.

## Responsibilities and boundaries

The registry describes available assets; the resolver assembles role-keyed
requests without knowing a task's required roles. Task validation and scene
assembly belong to [orchard_env][orchard-guide]; registered recipes belong to
[benchmark][benchmark-guide]. Episode target selection is a separate mechanism
in [task_components][components-guide]. Indexing an asset does not spawn it,
and a resolved candidate is not necessarily the active episode target.

## Architecture and lifecycle

```text
library directories + URDF/adjacent metadata
  -> build_asset_index() -> schema-versioned Parquet index
  -> AssetRegistry -> AssetFilter / AssetSampler
  -> AssetResolver(role requests, RNG, splits, snapshot)
  -> ObjectSpec or list[ObjectSpec] per role
  -> TaskAssets and environment configuration in orchard_env
```

Start with [registry/types.py][types] for `AssetMeta`, filters, and distractor
requests, then [registry.py][registry] for lookup/query/build APIs and
[asset_resolver.py][resolver] for request dispatch. Metadata loading is kept
separate from physical spec creation: [spec_builders.py][builders] provides the
built-in rigid/articulated builders and lazy imports needed at that boundary.

Resolver passes handle independently sampled targets, `same_as` clones, then
anchor-dependent distractors. Cloning creates a separately named spec from an
already sampled asset, rather than consuming another independent UUID. Results
retain role grouping; callers normalize singleton/list data with `TaskAssets`.

## Change routing and reuse

| Intended change | Change here; reuse first |
| --- | --- |
| Restrict task assets or clutter | Existing YAML request/filter fields and [AssetFilter][types]; avoid another library scanner. |
| Change count, sharing, or anchor-relative selection | [AssetResolver][resolver] and `AssetSampler`; distinguish `sample_count`, `same_as`, and `anchor`. |
| Add indexed metadata or a filter | [URDF parser][urdf], [index builder][index], `AssetMeta`, row decoding, and filter matching together. |
| Support a new physical spec type | `AssetRegistry.register_spec_builder()` and [spec builders][builders], with an orchard asset spec. |
| Freeze or partition eligible assets | Existing [snapshot][snapshot] and [split][splits] APIs; pass their resolved sets to the resolver. |
| Change articulated semantics | [joint_operations.py][operations] and its metadata consumers, not a second operation parser. |
| Diagnose a missing or stale asset | Index build report, schema checks, registry lookup, then the role-specific resolution error. |

## Development workflows

### Extend metadata, filtering, or indexing

1. Check whether existing tags, taxonomy, attributes, UUID sets, or a request
   filter already express the requirement. `query()` returns matches in UUID
   order; sampler methods accept an explicit NumPy generator.
2. For a new stored field, change metadata parsing, Parquet construction,
   `AssetMeta`, and registry row decoding together. Add filter semantics only
   where meaningful; indexed fields need not all become equality filters.
   Rebuild/version the index when the stored representation changes.
3. Use `build_asset_index()` and inspect `BuildReport` skips/warnings. Registry
   loading can build/rebuild under the index's inter-process lock; do not
   bypass that lock with a competing writer. Parser changes require deliberate
   rebuild validation, not an assumption that staleness detection covers every
   metadata-content edit.

### Extend request resolution or spec construction

1. Choose the existing request kind first: registry filtering, pinned UUID,
   direct USD path, clone, or distractor relative to a sampled anchor.
   For new request fields, update allowed-key validation and the corresponding
   dispatch path together; task-specific eligibility remains in task config.
2. New physical types use a builder registered by `spec_type`; registration is
   instance-local and replacement must be explicit. Follow the built-in
   builders for validated metadata, names, semantic role, and conversion to
   orchard specs. Keep heavyweight Isaac imports at construction time so
   metadata tools can import/query the registry independently.
3. Preserve seeded draw order, exclusion behavior, singleton/list output, and
   contextual `AssetResolutionError` causes. Exercise empty/insufficient pools,
   unknown types, malformed configs, and the intended task construction path.

### Restrict or reproduce a library view

Use `load_asset_splits()` and `load_snapshot()` against the same registry used
for resolution. Supply the resulting `AssetSplits` and snapshot UUID set to
`AssetResolver`; a YAML `split` label alone does not load a splits file.
Use existing snapshot composition for union/intersection/difference and retain
parent provenance rather than hand-editing derived UUID lists.

## Contracts and invariants

- Identity: UUIDs are authoritative; `asset_id` is a readable library identity
  that must also be unique in an index. A scene `prim_name` is not either one.
  A clone may share asset identity while retaining a distinct scene name.
- Sampling: query/pool order is deterministic before RNG sampling. Independent
  filtered targets exclude committed UUIDs; clones intentionally reuse one.
  Multi-sampling requests produce simultaneously present objects, not a lazy
  episode target pool. `same_as` requires a single independently resolved
  source, not a clone chain or a multi-sample source.
- Filters: capability tags use AND/subset matching. Color/shape/material are
  set-valued; anchor `match` uses overlap and `differ` uses disjointness for
  those fields. Distractors require the minimum pool size, then draw up to
  `min(pool size, max_count)`; the range is not a uniform random count.
- Restrictions: split and active-snapshot restrictions intersect for filtered
  requests. Pinned UUIDs take precedence and warn on filter/scope mismatches;
  do not treat them as filtered sampling. Direct USD requests reject registry
  `uuid`/`filter`/`split` keys and use their dedicated construction path.
- Splits/snapshots: splits require a nonempty seen set and disjoint UUID sets;
  loaders check registry membership. Snapshot loading checks structure, name,
  UUID membership, and available parent checksums. Neither format replaces the
  asset library or embeds physical assets.
- Persistence: default indexes live beneath the asset root with a
  schema-specific name. The optional temporary-cache path is used only when
  explicitly supplied. Preserve schema validation, lock ownership, duplicate
  detection, and error reporting when changing storage or rebuild behavior.

## On-demand paths

- [Snapshot CLI and composition][snapshot-cli] expose existing library-freezing
  workflows; use them rather than another manifest format.
- [Articulation metadata][operations] validates semantic joints, operations,
  interaction links, and operation starts. Coordinate vocabulary changes with
  [contracts][contracts-guide] and reset/validator consumers.
- Absent-object instruction resolution uses `resolve_absent_referent()` on the
  same resolver; instruction binding and terminal scoring stay in the task
  components layer.

## Validation and further reading

Start with [registry tests][registry-tests] for parsing/indexing, filters,
sampling, builders, and import hygiene; [resolver tests][resolver-tests] for
request modes; [splits][split-tests], [snapshots][snapshot-tests], and
[joint-operation tests][operation-tests] for their formats.

```bash
pytest -c tests/pytest.ini \
  tests/python/robo_orchard_sim_ut/asset_manager/registry/test_filter.py \
  tests/python/robo_orchard_sim_ut/asset_manager/resolver/test_asset_resolver.py
```

These paths load the Isaac subtree's fixture; follow root `AGENTS.md` for the
runtime setup. The import-hygiene test separately checks a fresh subprocess
without eagerly importing Isaac. Index/query checks do not prove a spec can
spawn: validate a registered benchmark build when metadata or builders change.

[orchard-guide]: orchard_env.md
[benchmark-guide]: benchmark.md
[components-guide]: task_components.md
[contracts-guide]: contracts.md
[types]: ../../robo_orchard_sim/asset_manager/registry/types.py
[registry]: ../../robo_orchard_sim/asset_manager/registry/registry.py
[resolver]: ../../robo_orchard_sim/asset_manager/resolver/asset_resolver.py
[builders]: ../../robo_orchard_sim/asset_manager/registry/spec_builders.py
[urdf]: ../../robo_orchard_sim/asset_manager/metadata/urdf.py
[index]: ../../robo_orchard_sim/asset_manager/registry/build_index.py
[snapshot]: ../../robo_orchard_sim/asset_manager/snapshot/snapshot.py
[splits]: ../../robo_orchard_sim/asset_manager/splits/splits.py
[operations]: ../../robo_orchard_sim/asset_manager/metadata/joint_operations.py
[snapshot-cli]: ../../robo_orchard_sim/asset_manager/snapshot/cli.py
[registry-tests]: ../../tests/python/robo_orchard_sim_ut/asset_manager/registry/
[resolver-tests]: ../../tests/python/robo_orchard_sim_ut/asset_manager/resolver/
[split-tests]: ../../tests/python/robo_orchard_sim_ut/asset_manager/splits/
[snapshot-tests]: ../../tests/python/robo_orchard_sim_ut/asset_manager/snapshot/
[operation-tests]: ../../tests/python/robo_orchard_sim_ut/asset_manager/metadata/test_joint_operations.py
