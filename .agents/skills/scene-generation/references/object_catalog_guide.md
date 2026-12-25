# Object Catalog Reference — Orchard AssetRegistry

Use Orchard AssetRegistry to look up UUIDs, names, categories, descriptions,
and resolved USD paths for the configured asset library. Report the count
from the active index.

## Registry Entry Format

Each `AssetMeta` includes:

| Field | Use |
| --- | --- |
| `uuid` | Reusable asset identity selected by a scene object |
| `asset_id`, `name`, `description` | Discovery/display, not unique scene prim names |
| `category`, `super_category`, `domain`, `tags` | Existing taxonomy and filtering |
| `usd_path` | Actual resolved USD file |
| `spec_type` | Existing `usd.rigid_object` or `usd.articulation` builder |
| `real_mass` | Existing rigid builder mass configuration |
| `aabb_*_min`, `aabb_*_max` | Optional six-component local bounds, not a `dims` field |

## Object Classes

List the active categories with `registry.all_categories()` or search
with `AssetFilter`.

```bash
<PYTHON> examples/manipulation-app/scripts/generate_scene.py query \
    --asset-root <asset_root> --category bowl --limit 20
```

`total` reports all matching assets; `assets` is only the requested page.
For programmatic filtering use `AssetRegistry.query(AssetFilter(...))`.

## Selecting Objects

- Match objects to the user’s scene description using Registry metadata.
- Preserve each selected UUID verbatim and use a unique instance `name`.
- Multiple instances may reference the same UUID (`banana`, `banana_1`).
- Use `get_meta(uuid)` and `build_spec(meta, name=..., role="object")`; retain
  rigid/articulation dispatch and existing initialization/spawner configuration.
- Dimensions and center offsets must describe the effective output geometry.
  Valid cfg bounds may already include scale; never scale them twice. Measure
  only selected assets when frame/unit/initial-joint geometry is uncertain.
- Missing UUID/USD, invalid scale and unavailable geometry are errors, not
  grounds for silently dropping an object or substituting a generic cube.
- Additional articulation scale is not implemented by `ObjectSpec`; use existing
  template/spawner scale and reject unsupported extra scaling.
- Custom assets and refreshes use existing Orchard registration/indexing.
  Do not scan arbitrary USD paths as an additional scene asset source.
- `shelf_levels` and `support_footprint_inset_m` must come from reliable data or
  explicit `object_metadata`. Interaction annotations do not imply shelf or
  cavity geometry; no global Registry schema extension is needed.
