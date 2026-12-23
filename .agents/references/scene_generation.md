# Scene Generation Module Guide

This module migrates RoboLab scenegen, replacing its object catalog with the
existing Orchard AssetRegistry. It is not a task, role-binding, evaluation or
strict replay platform.

## Architecture

```text
scene-generation Skill: description -> selected UUIDs + objects/predicates
  -> runtime/scene_builder: Registry dispatch + RoomTableScene + effective geometry
  -> core/solver: SpatialSolver -> PhysicalSolver -> feedback (numerical only)
  -> USD/USDA: solved center/root pose, asset arcs, actual physical overrides
  -> runtime/settling: load -> settle -> save links/joints -> screenshot
```

- Pure layout code: `robo_orchard_sim/scene_generation/core/`.
- Runtime entry points: `robo_orchard_sim/scene_generation/runtime/runner.py`.
- The five core modules own predicates, two layout solvers, numerical geometry
  and feedback. They accept ordinary data and local random sources, never
  Registry/config/scene objects, paths, USD or Isaac dependencies. Runtime may
  import core; core must not import runtime, including delayed imports.
- The four runtime modules own scene construction, physical execution, workflow
  orchestration and CLI. `scene_builder.py` combines Registry adaptation, USD
  geometry measurement, background/assets and persistence. No parallel
  `pipeline/scene_generation/` implementation is retained.
- CLI: `examples/manipulation-app/scripts/generate_scene.py` (`run`, `query`, `generate`,
  `settle`). Registry query and input/file checks do not start Isaac.
- Source/version/license and necessary runtime deviations: `UPSTREAM.md`.
- User workflow: `.agents/skills/scene-generation/SKILL.md`.

## Contracts and boundaries

- Instance `name` is unique; `uuid` selects a reusable Registry asset.
- `objects`, `predicates`, optional original `object_metadata` are generation
  input only, not a required downstream scene.json publication protocol.
- Existing builders own type and physical configuration. Do not copy metadata
  into a second catalog or change Resolver/splits/snapshots.
- Use effective output dimensions and center offsets. Do not double-apply cfg
  scale, assume a centered root, or replace solved physical z/yaw on export.
- Generation reserves the origin for an arm: the entire effective, rotated
  bounding box of every generated object must satisfy world `min_x > 0.2` m.
  The usable table is intersected with this half-space; background assets
  are unchanged. Explicit or relative placements crossing the boundary fail
  rather than being clamped into the allowed region. The core adapter keeps
  this optional through `solve_layout(..., min_object_x=...)`.
- Measured world bounds are checked before generation export and again after
  settling, before either USD or PNG output. All scenes use the same fixed
  limit, regardless of scene metadata; there is no legacy-scene exemption.
  This is a geometric reservation, not robot collision
  checking or a guarantee about later articulation motion.
- Articulations keep initial configuration, physical links/joints/fixed roots,
  limits and drives. Additional unsupported scale errors. No joint solving,
  action/controller creation, automatic locking or rigid-body fallback.
- Only one caller-owned Isaac app and stepping context. Use the existing
  launcher/viewport; do not construct OrchardEnv, task or embodiment.
- Scene generation does not require environment/recording managers or MCAP
  at runtime. `SceneBase` imports its optional recording-hook type only during
  type checking; `get_record_terms()` remains available to other workflows
  and returns an empty mapping by default. Project-wide recording dependency
  declarations are unchanged; this boundary concerns runtime imports, not
  separate packaging extras.
- The default Skill uses `run` to generate, settle and capture with one
  caller-owned app. Generation and settling retain separate stage and
  SimulationContext lifecycles. Independent `generate` and `settle` commands
  remain available. Persist outputs and flush results before application
  shutdown; the launcher watchdog means an exit code alone is not success.
- The `run`, `generate` and `settle` CLI commands launch with `headless=True`,
  `enable_cameras=True` and `virtual_display=False`. They do not start Xvfb
  or change the shared launcher defaults.
- `run` protects final USD/PNG and the input; it has no `--replace`. Its solved
  source stays under the reported workspace `.tmp/scene-generation/` directory
  after success or failure. Results report `app_launch`, `generate` and
  `settle_and_capture` seconds; failures include the phase and partial timings.
- Generation solves placement; settling performs physics and saves geometry.
  PNG capture uses a world-space left-back elevated eye at
  `(-1.2, 2.0, 1.4)` meters (back is -X, left is +Y), preserving the scene
  viewer look target without modifying the shared scene viewer configuration.
  The original displacement validation is separately available from
  `scene_generation.runtime.settling.validate_scene(app, scene_path)`;
  unavailable/unexecuted physics errors. `PhysicalSolver` performs numerical
  placement only and does not own an application or execute physics.
- Existing files are protected; `settle --replace` is explicit in-place saving.
  All temporary outputs/logs go under the workspace `.tmp/`.

## Validation

```bash
python3 -m pytest -c tests/pytest.ini tests/python/scene_generation
python3 -m pytest -c tests/pytest.ini tests/python/robo_orchard_sim_ut/scene_generation
```

The first command checks numerical behavior, import boundaries, CLI prechecks
and file protection without an external RoboLab checkout. The second requires
the existing Isaac test launcher fixture and checks reopened geometry, physical
state, application reuse and screenshots. Migration-only source/workflow
comparisons are not part of the maintained regression suite.

Runtime tests use temporary USD/Registry assets rather than loading the full
default room asset library. Settling tests own physical-state assertions;
runner tests cover successful orchestration/application reuse and failure/file
protection without repeating settling physics checks.
