# USD Scene Format Reference

## Scene Structure

Scenes are USDA (ASCII USD) files in the user-confirmed output directory.
They reuse `RoomTableScene`, which provides:
- Physics scene configuration
- Existing Orchard room and table assets with their configured transforms
- Existing lighting and observation view

No robot, task, embodiment or EnvBuilder is required. Use the configured
`RoomTableScene` as provided.

## Table Geometry

- Obtain the table range from the actual spawned `RoomTableScene` table.
- The table root translation is not the top surface; honor existing scale.
- Use the measured horizontal range for solving and its upper Z for export.
- Example coordinates are illustrative; check them against the actual table.

## Coordinate System

- Units: meters in the generated stage
- Up axis: Z
- Front: +X direction
- Left: +Y direction
- Right: -Y direction
- Solver z is relative to the tabletop; output z is in the stage frame.

## Robot-Origin Clearance

The world origin is reserved for a robot arm. Every generated object must
have its **entire effective bounding box** strictly beyond world X = 0.2 m:
`min_x > 0.2`, not merely a center or asset-root X greater than 0.2.
For an upright box, check
`center_x - (width * abs(cos(yaw)) + depth * abs(sin(yaw))) / 2 > 0.2`.
Account for measured scale, center offsets and all rotations, including tilt.

Sampling uses the intersection of the measured tabletop and the allowed
region. The same restriction applies to explicit, relative, stacked and
contained placements; infeasible layouts fail instead of silently shifting
objects across the boundary. Tables, rooms and other background are unchanged.
Measured geometry is checked before export and after settling before saving
USD or PNG. All scenes must satisfy the same fixed limit, regardless of scene
metadata. `settle` rejects violations without moving objects to compensate;
there is no legacy-scene exemption.
This reservation is not a full robot/object collision check.

## PNG Viewpoint

Generated PNGs use an elevated world-space left-back viewpoint, with camera
position `(-1.2, 2.0, 1.4)` meters: -X is back, +Y is left, and +Z is up.
The look target is inherited from the scene viewer (the default is the world
origin). This override applies only to scene-generation PNG capture; it does
not change the shared `RoomTableScene` viewer or object placements.

## Object Prim Format

Each instance has a placement Xform `/World/Objects/<name>`, with its existing
spawner-created asset at `Asset`. The wrapper contains UUID, source USD path
and spec type in `customData.sceneGeneration`. Instances are not renamed to UUIDs.

Use `scene_generation.runtime.scene_builder` rather than manually writing bare payloads:
existing mass, gravity and rigid properties must actually be authored, while
articulation links/joints/limits/drives and initial shape remain intact.

### Key fields
- **Prim name** — unique scene instance name, independent of Registry identity
- **Asset reference** — resolvable actual Registry USD path, including nested outputs
- **Placement translation** — solved center minus the rotated effective center offset
- **Placement orientation** — solved yaw/pitch/roll converted to wxyz quaternion
- **Scale** — existing cfg/spawner effective scale, applied exactly once

## Complete Scene Template

Use the existing generation command rather than a second hand-written template:

```bash
<ISAACSIM_PYTHON> examples/manipulation-app/scripts/generate_scene.py generate \
    .tmp/scene-generation/selection.yaml \
    --asset-root <asset_root> --output <confirmed_output>/scene.usda
```

It emits `#usda 1.0`, `defaultPrim = "World"`, meter units and Z-up, the existing
background, and typed object instances. Layer-stack export retains asset arcs
and authored overrides, rather than only a raw asset payload.

## Placement Guidelines

### Check that the objects fit

The solver uses the measured tabletop and each selected object's effective
footprint, including its scale and orientation. For example, a wide tray
and a tall, narrow bottle need different amounts of tabletop space. When
specifying a relative distance, allow room for both footprints: the
distance is measured between their centers. If the solver cannot fit the
arrangement, adjust only spacing left to the assistant or ask the user
which constraint can change.

### Z Height Calculation

For objects placed on the table, initialize the box center at:

```text
center_z = measured_table_top_z + object_height / 2 + 0.002
root_position = solved_center - rotated_effective_box_center_offset
```

For stacking, shelf placement or containment, preserve PhysicalSolver’s z.
Add the table height once; never overwrite physical solved z with half-height.

### Orientation
- Upright: quaternion `(1, 0, 0, 0)` only when the solved orientation is identity
- For solved yaw in radians: `(cos(yaw/2), 0, 0, sin(yaw/2))`
- Runtime link transforms may use matrix ops to preserve configured scale.

## Scene Input Example

Write this example to `.tmp/scene-generation/selection.yaml`, replacing
placeholders with actual Registry UUIDs. This is generation input, not a
required scene publication manifest.

```yaml
objects:
  - name: bowl
    uuid: <selected-bowl-uuid>
  - name: fruit
    uuid: <selected-fruit-uuid>
predicates:
  - type: place-on-base
    object: bowl
    x: 0.4
    y: 0.0
    yaw: 20
  - type: place-in
    objects: [fruit]
    container: bowl
```

After generation automatically settle/save/screenshot, then reopen the saved USD
to check the actual geometry and references. Articulations must persist final
link and joint-related shape, not just outer placement Xforms.
