# Expressing a tabletop arrangement

This reference describes the input accepted by RoboOrchard's
`parse_predicates_from_dict` and what `solve_layout` actually applies.
Predicates refer to instance names from `objects`, never Registry UUIDs.
Each table object needs a position and yaw; for supported or contained
objects the physical solve supplies their placement.

## Position, heading and alignment

| Intent | Request mapping |
| --- | --- |
| Anchor an object | `{type: place-on-base, object: tin, x: 0.48, y: 0.07, yaw: 20}` |
| Offset from another object | `{type: front-of, object: spoon, reference: tin, distance: 0.18}` |
| Let the solver find open tabletop | `{type: place-anywhere, object: spoon}` |
| Supply a variable heading | `{type: random-rot, object: spoon}` |

Horizontal coordinates describe effective box centers in meters. World
front is +X, back is -X, left is +Y, and right is -Y. `front-of` and
`back-of` change X; `left-of` and `right-of` change Y. The offset is
center to center, not edge clearance. If not given, it is 0.1 m; give a
positive distance that accommodates both footprints. A relative predicate
can inherit the other axis from a positioned reference but does not
assign yaw.

For a relative pose, add `random-rot` or an explicit facing predicate
unless a base predicate already supplies yaw. `yaw` is in degrees. The
solver's heading presets are `facing-right` = 0°, `facing-front` = 90°,
`facing-left` = 180°, and `facing-back` = 270°; the visible heading also
depends on how the asset was authored. When no yaw is supplied, base
placement can choose one; a facing preset takes precedence over
`random-rot`, but does not override explicit base yaw.

For a straight row, give members a shared X and distinct Y values (or the
opposite for a front-to-back row), checking their actual widths and
headings. The parser recognizes `align-left`, `align-right`,
`align-front`, `align-back`, `align-center-lr` and `align-center-fb`, but
the solver does not enforce them. Do not emit an `align-*` predicate.

Example: place two items along a front/back axis at the same Y:

```yaml
predicates:
  - {type: place-on-base, object: tea_tin, x: 0.45, y: -0.04, yaw: 0}
  - {type: front-of, object: tea_scoop, reference: tea_tin, distance: 0.18}
  - {type: facing-front, object: tea_scoop}
```

## Support, shelves and containers

- Use `{type: place-on, object: lid, support: storage_box}` to stack on
  top of a named support. A chain works when its base is placed and
  dependencies terminate. Keep the supported object off the table layout.
  `position: edge` tries edge candidates first. The default `stability:
  stable` chooses zero yaw if none is set; `unstable` chooses a random
  angle and `neutral` a quarter turn. This setting does not validate
  stability. The parser accepts `support_ratio`, but the current solver
  checks footprint fit without applying this ratio.
- For a shelf, add `shelf_level` (zero-based; `support_level` is an
  alias) and provide the measured heights from the support's bottom in
  `object_metadata.<support>.shelf_levels`. Optional
  `support_footprint_inset_m` describes a measured inset. Missing shelf
  data is an error; the solver cannot discover it or move joints.
- Use `{type: place-in, objects: [lime, lime_1], container: tray}` to
  pack items together above a container opening so they can settle into
  it. A single item can use `object` instead of `objects`. Position the
  container first in the layout. This is an approximation, so check
  that items actually end up inside after physics.

Example: support a shallow insert above a tabletop base and place two
items in it:

```yaml
predicates:
  - {type: place-on-base, object: pedestal, x: 0.48, y: 0.04, yaw: 0}
  - {type: place-on, object: insert, support: pedestal}
  - {type: place-in, objects: [bead, bead_1], container: insert}
```

## When solving fails

Use effective measured dimensions, not raw unscaled metadata. The usable
area is the measured table intersected with world X > 0.2 m. The complete
oriented bounds of all objects must clear that boundary, including
supports and contents. All example coordinates are illustrative.

Check for unknown names, reference cycles, missing XY or yaw, undersized
supports or openings, and overlapping or out-of-bounds footprints. Give
each target one clear placement intent and avoid combining incompatible
rules in the hope the solver will choose one. Keep the solved Z and yaw
when exporting; do not lay a stacked object back on the table. If numerical
placement succeeds but the reopened settled scene fails a relation, report
the mismatch and propose a geometry or placement adjustment.
