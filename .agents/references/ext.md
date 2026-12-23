# Isaac Runtime Extensions Module Guide

`robo_orchard_sim/ext/` adapts Isaac configuration, assets, scenes, sensors,
simulation contexts, and manager terms to RoboOrchard. It executes environment
configuration and provides reset, observation, control, and recording features
used by the higher-level environment and pipeline layers.

## Responsibilities and boundaries

This module owns runtime integration, not benchmark/task policy.
[orchard_env][orchard-guide] composes configuration fragments;
[task_components][components-guide] supplies reusable action/validation logic;
[pipeline][pipeline-guide] orchestrates episodes and results. A different task
reset range, camera placement, or recording choice normally changes a provider
or its configuration, not the environment step loop.

## Architecture and lifecycle

The main areas are `cfg_wrappers/` for typed Isaac configuration, `models/` for
physical assets/scenes/sensors, `envs/` for runtime/managers, and `sim/` for
simulation context and viewport integration.

```text
orchard environment configuration
  -> IsaacEnvContextManager -> SimulationContextManager + configured env
  -> InteractiveScene creates grouped assets and sensors
  -> reset: pre-record hook -> base reset -> ResetEvent -> observations
  -> step: process action -> physics/action substeps -> observations -> record
  -> close environment/recording -> release simulation context
```

Read [manager_based_env.py][environment] and [env_base.py][env-base] for the
runtime handoff. `ResetEvent` carries role bindings without interpreting task
semantics; the relevant reset term consumes them. Physics substeps use
`decimation`, render on the simulation render interval, and update scene state
before observation/recording at the outer step boundary.

## Change routing and reuse

| Intended change | Change here; reuse first |
| --- | --- |
| Expose an Isaac config field | Existing [cfg wrapper patterns][asset-cfg] and [conversion helper][config-helper]; preserve callable/class serialization. |
| Add an asset/sensor runtime type | Existing model/config pair, [PrimClassCfg][prim], and [InteractiveScene][scene] instantiation. |
| Change reset behavior | Existing [event terms][events], with configuration supplied by the owning task/embodiment/scene. |
| Add observed state or camera output | [observation terms][observations] and existing sensor data interfaces. |
| Add joint control behavior | Existing [articulation action terms][actions] and embodiment mappings; generic `ActionManager` comes from core. |
| Change recording contents | Existing [MCAP record terms][mcap] and provider `get_record_terms()`. |
| Change when recording starts/stops | [RecordController][controllers] before changing the recording manager. |
| Change recording transport/performance | [ParallelRecordManager][parallel], snapshots, worker queue, and flush/statistics behavior together. |

## Development workflows

### Extend configuration, assets, or sensors

1. Reuse `isaac_configclass2pydantic()` and existing wrappers for an upstream
   config type. Runtime classes remain selected through `class_type`, and
   spawners through their callable configuration. Verify serialization and
   round-trip construction instead of copying an Isaac config wholesale.
2. Follow an existing model/config pair. Scene creation expands prim-path
   placeholders, invokes configured runtime classes, and classifies sensors,
   articulations, rigid objects, and extra transforms. A new accepted type
   needs that construction path as well as a config declaration.
3. Coordinate sensor data, observation terms, recording, and policy consumers
   if the payload changes. For contacts, use the existing wrapped sensor and
   binding mechanisms; invalid/incomplete contact buffers are rejected, not
   silently truncated. See [contact_sensor.py][contact-sensor].

### Extend a reset, observation, or action term

1. Check the existing term/config and provider interface first. Implement a
   reusable runtime term when configuration or composition is insufficient;
   keep task-specific role eligibility and thresholds in the task layer.
2. Preserve event topic, `SceneEntityCfg` resolution, env IDs, reset seeds,
   device, and frame conventions. Use role bindings for operation-aware reset
   rather than selecting a second target inside a term.
3. Test the term alone and through environment reset/step. Some reset paths
   change root poses, velocities, joints, and targets together; preserving just
   one buffer can leave physically inconsistent state.

### Extend recording

Keep recording dependencies off configuration-only import paths. The MCAP
protobuf writer is loaded when a recorder starts; Foxglove and joint schemas
are loaded when their terms produce messages. Embodiment registration and
task YAML generation must not require these packages. Actual recording still
requires the writer and the schemas for the enabled terms.

1. Separate record contents from control: a `RecordTermBase` converts selected
   data into messages; a controller decides start/stop on reset/step/manual
   hooks. Existing controllers cover NoOp, manual, episode, and stationary
   starts. Externally requested start/stop requires a manual controller.
2. Reuse the asynchronous backend for encoding/writing. The simulation thread
   reserves bounded frame slots and builds CPU snapshots; the worker processes
   coherent snapshots and metadata. New terms must work with this ownership
   boundary, not read mutable live simulator buffers later on the worker.
3. Preserve terminal metadata and stop/flush barriers. A stop request can leave
   output finalizing after `running` becomes false; `close()` waits for worker
   completion and surfaces failures/timeouts. Inspect recording statistics and
   emitted messages as well as whether a file exists.

## Contracts and invariants

- Import/lifecycle: initialize the Isaac application before simulator-dependent
  runtime imports. Reuse context managers for environment/stage lifetime;
  assets and sensors may own callbacks that must be released before tearing
  down their stage. App launch belongs to the launcher/caller, not a term.
- Identity: grouped assets are looked up as `namespace/name`; this is distinct
  from a prim path. `SceneEntityCfg` resolves joints/bodies against the live
  scene; names, regex specs, and resolved IDs are different representations.
  Sensor filter paths also need placeholder expansion.
- Step semantics: actions are keyed by term name. `step(None)` skips action
  processing; action application depends on `apply_action_when_no_action`.
  Current manager-based returns have no implemented reward/termination rubric;
  task success and stopping policy are higher-layer concerns.
- Reset semantics: pre-reset recording runs before reset; role-aware reset
  events run before post-reset observations/recording. Preserve this order when
  adding side effects.
- Recording: source keys, frames, topics, record modes, and step/render timing
  must remain aligned. The builder owns configured record frequencies; actual
  message timing uses simulation steps, not worker wall-clock scheduling.
  A bounded full queue can drop frames; do not assume every observed step was
  written or turn that condition into an unbounded allocation.
- API ownership: `IsaacActionManager` is deprecated in favor of core
  `ActionManager`. Preserve the existing manager/term contracts rather than
  treating every wrapper as a new independent framework.

## On-demand paths

- [SimulationContextManager][sim-context] handles stage/context lifecycle;
  [InteractiveScene][scene] handles grouped asset creation and teardown.
- [RecordManager][record-manager] owns synchronous term/message behavior;
  [RecordingWorker][worker] owns asynchronous command order and errors;
  [CpuSnapshotCopies][cpu-snapshot] owns safe CPU copies and readiness events.
  Changes to any of these need parallel-backend parity checks.

## Validation and further reading

Use [model/config tests][model-tests] for wrappers/scenes/sensors,
[event integration tests][event-tests] for reset behavior, and
[record-manager][record-tests] / [parallel-manager tests][parallel-tests]
for controller, snapshot, queue, and lifecycle changes.

```bash
pytest -c tests/pytest.ini \
  tests/python/robo_orchard_sim_ut/envs/test_record_manager.py \
  tests/python/robo_orchard_sim_ut/envs/test_parallel_record_manager.py
```

These paths load the Isaac fixture; follow root `AGENTS.md`. After changing
live assets, actions, or sensors, validate through an existing orchard task.
For recording changes, inspect a short finalized MCAP, data coherence, terminal
metadata, drop/error statistics, and clean shutdown. Mock or configuration-only
coverage cannot prove physical behavior or successful asynchronous flushing.

[orchard-guide]: orchard_env.md
[components-guide]: task_components.md
[pipeline-guide]: pipeline.md
[environment]: ../../robo_orchard_sim/ext/envs/manager_based_env.py
[env-base]: ../../robo_orchard_sim/ext/envs/env_base.py
[asset-cfg]: ../../robo_orchard_sim/ext/cfg_wrappers/assets_cfg.py
[config-helper]: ../../robo_orchard_sim/utils/config.py
[prim]: ../../robo_orchard_sim/ext/models/prim.py
[scene]: ../../robo_orchard_sim/ext/models/scenes/interactive_scene.py
[events]: ../../robo_orchard_sim/ext/envs/managers/events/
[observations]: ../../robo_orchard_sim/ext/envs/managers/observations/
[actions]: ../../robo_orchard_sim/ext/envs/managers/actions/articulation/
[mcap]: ../../robo_orchard_sim/ext/envs/managers/record/mcap/
[controllers]: ../../robo_orchard_sim/ext/envs/managers/record/record_controller.py
[parallel]: ../../robo_orchard_sim/ext/envs/managers/record/parallel_record_manager.py
[contact-sensor]: ../../robo_orchard_sim/ext/models/sensors/contact_sensor.py
[sim-context]: ../../robo_orchard_sim/ext/sim/context.py
[record-manager]: ../../robo_orchard_sim/ext/envs/managers/record/record_manager.py
[worker]: ../../robo_orchard_sim/ext/envs/managers/record/recording_worker.py
[cpu-snapshot]: ../../robo_orchard_sim/ext/envs/managers/record/cpu_snapshot.py
[model-tests]: ../../tests/python/robo_orchard_sim_ut/models/
[event-tests]: ../../tests/python/robo_orchard_sim_ut/envs/isaac/
[record-tests]: ../../tests/python/robo_orchard_sim_ut/envs/test_record_manager.py
[parallel-tests]: ../../tests/python/robo_orchard_sim_ut/envs/test_parallel_record_manager.py
