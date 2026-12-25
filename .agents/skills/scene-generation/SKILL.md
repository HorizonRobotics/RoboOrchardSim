---
name: scene-generation
description: >
  Build robot-independent RoboOrchard tabletop USDA scenes from a user's
  description, including spatial arrangements, stacked or contained objects,
  and articulated assets. Also use to settle an existing tabletop scene.
license: Apache-2.0
---

# Make a RoboOrchard tabletop scene

Turn the requested arrangement into a scene that can be reopened without
choosing a robot or defining a task. For a new scene, deliver the settled
USDA, a PNG preview, and a short inventory of the finished arrangement.

For a request to settle an existing scene, go directly to
[Separate operations](#separate-operations).

## Start a new scene

Use the configured AssetRegistry and `RoomTableScene` assets. Use the
existing Isaac Python environment and run commands from this checkout. If
the environment is installed against another checkout, point `PYTHONPATH`
at this one for the commands. See the [repository setup](../../../README.md)
for asset configuration. The scene's background comes from `ORCHARD_ASSET`;
the object library comes from `--asset-root` or `ORCHARD_ASSET_LIBRARY`.
Pass `--asset-index` consistently when the index is not at its default path.

First query the library read-only, without starting Isaac. Use the unfiltered
`total` from the result, not the number of rows displayed:

```bash
<python> examples/manipulation-app/scripts/generate_scene.py query \
    --asset-root <library> --limit 1
```

If the query fails, report the error and stop. Once it succeeds, show the
following English introduction **verbatim** for the first new scene in the
conversation. Replace only `{asset_root}` and `{total}` with the actual values.

> Let’s set up your tabletop scene. You’ll get a `.usda` file and a PNG preview.
>
> **What would you like to arrange?** Describe the items, how many you want, and where they belong. You can leave details like spacing and orientation to me.
>
> **How should I save it?** You can give me a filename or let me suggest one. Please confirm the destination folder before I write any files.
>
> **Asset library:** `{asset_root}` · `{total}` indexed assets. If an item is unavailable, I’ll show you the closest matches and ask before making a substitution.

Before proposing a path, check both `<directory>/<stem>.usda` and
`<directory>/_images/<stem>.png` read-only. If either exists, preserve
both, explain the conflict and propose a stem unused by either file.

In the same message as the introduction, continue in the user's language:

- Summarize the items, count and relationships already specified. Ask only
  about missing details that affect the result. If they need a starting
  point, give an example: “Put two pears in a tray and a blue cup beside
  it, four items in all.” They can also give just a theme and let you
  propose three to five items and a layout.
- Suggest a descriptive snake_case `.usda` filename if missing. Show the
  user's directory or suggest `artifacts/scenes/generated/`. Ask them to
  confirm that directory **even if they supplied it in the initial request**.
  Include any proposed filename or suffix correction in the same question.

Wait for the user's explicit directory confirmation before writing **any**
files, including temporary requests and logs. For subsequent scenes in this
conversation, skip the introduction and reuse the confirmed directory
unless the user changes it. Confirm any missing `.usda` suffix correction.

Recheck both paths before each attempt. For any conflict, wait for the
user to approve the replacement name or choose another destination.

## Resolve assets and encode the arrangement

```bash
<python> examples/manipulation-app/scripts/generate_scene.py query \
    --asset-root <library> --category <category> --limit 20
```

Show matching names, UUIDs, categories, and descriptions when proposing
assets. Report the library and its unfiltered `total` if it changes.
Use available categories, tags, and spec types to narrow the search.
If no match exists, explain the gap and ask about an alternative or an asset
registered through the existing indexing workflow. Never invent a UUID or
build another catalog by scanning USD paths. See the
[asset selection reference](references/object_catalog_guide.md) for fields.

After the destination is confirmed, use a fresh directory under the
workspace's `.tmp/` for the request and logs. Point `TMPDIR`, `TMP` and
`TEMP` at the absolute workspace `.tmp/`. Author one YAML or JSON mapping:

- `objects`: each entry has an instance `name` and an exact Registry
  `uuid`. Use unique names matching `[A-Za-z_][A-Za-z0-9_]*`. For repeats
  of the same asset, reuse its UUID and use names such as `pear`,
  `pear_1`, and `pear_2`. Optional three-axis `scale` is for rigid
  objects; preserve articulated assets' configured scale and joint state.
- `predicates`: express the requested positions and physical relations
  using those instance names. Use the [placement reference](references/predicates.md)
  to build supported predicates and complete poses. Consult the
  [scene format](references/scene_format.md) for stage geometry and export.
  The runtime measures the actual tabletop. All object bounds must stay
  beyond world X = 0.2 m, including after settling. Allow room for the
  full rotated footprint; do not silently clamp a requested placement.
- `object_metadata`: add only when reliable geometry data is needed,
  for example measured shelf heights. Do not infer them from asset tags.

Keep this mapping as working input. The final USDA is the scene artifact;
no extra manifest or task YAML is needed. The existing exporter owns the
background, measured geometry, asset root offsets, references and physical
properties, including articulation links, joints, limits and drives.

## Generate and review

Use the combined command with a new scene path and preview path:

```bash
<isaac-python> examples/manipulation-app/scripts/generate_scene.py run \
    <request.yaml> --asset-root <library> \
    --output <directory>/<stem>.usda \
    --screenshot <directory>/_images/<stem>.png
```

Allow up to 600 seconds. This solves placement, exports the solved stage,
settles it for 300 steps by default, and captures the scene viewport in the
same headless Isaac application. Override `--steps` only for a different
requested settling budget. The CLI opens the viewport for capture; do not
add a display server, open a second app for the preview, or settle again
after success.

1. Require the explicit successful result with `placement_solved` and
   `settled` both true, plus a readable final USDA and PNG. A zero exit
   status alone is insufficient.
2. Reopen the scene and check that the World stage, table and asset
   references resolve, and that requested counts, positions, orientations,
   supports and containment are reflected in the settled geometry. Use
   measured bounds rather than root translations to judge tabletop contact,
   rotation, scale or origin clearance. Check that articulated assets retain
   their link and joint state. Settling is not a task-success, reachability
   or displacement-validation result.
3. Open and show the PNG. Report the artifact paths and a short table of
   instances, assets and resulting placement. Offer the existing
   [task-generation](../task-generation/SKILL.md) workflow for a separate
   task request, or a separate simulation check if needed.

For a separate displacement check, the runtime provides
`scene_generation.runtime.settling.validate_scene(app, scene_path)`.
Only report displacement validation as passed if that check ran and
returned success; it is not part of `run`.

## Handle a failed attempt

Preserve the request, logs and any outputs. Report the failed phase, the
specific constraint or runtime error, and the retained work directory.

- **Spacing only:** If the solver identified insufficient spacing as the
  sole problem and you chose the spacing, you may increase it and retry
  once while preserving all requested relationships. Recheck both output
  paths and use a fresh work directory. If it still fails, stop and ask
  the user how to proceed.
- **Insufficient room or other layout constraints:** Explain what will not
  fit. Suggest feasible options such as spreading items apart, choosing
  a larger container or smaller items, or reducing the count. Ask before
  changing any requested count, attribute, distance or relationship.
- **Timeout or initialization failure (including CUDA or Vulkan):** Stop.
  Do not automatically retry, switch devices or attempt environment repairs.
- **Physics, capture or verification failure:** Do not report success even
  if files exist. If the settled scene violates a requested relationship,
  describe the mismatch (for example, a pear rolled out of the tray) and
  suggest a correction. Do not apply the spacing retry to a settled scene.

## Separate operations

Use `generate <request.yaml> --output <new.usda>` for a solved stage without
settling (with the same asset settings as `run`). To settle an existing
stage, use the same script with
`settle --scene <input.usda> --output <new.usda>`, adding
`--screenshot <new.png>` when requested. Verify the reopened geometry and
requested artifacts as above. Use `settle --replace` only for an explicitly
authorized in-place update of that specific scene. Neither operation
authorizes building a task or changing a robot configuration.
