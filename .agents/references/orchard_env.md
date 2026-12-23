# Orchard Environment Module Guide

`robo_orchard_sim/orchard_env/` provides composable scenes, robot embodiments,
asset descriptions, and task templates. It combines them into Isaac
environment configurations for benchmark tasks, data synthesis, and policy
evaluation. Use the change-routing table to find the relevant extension point.

## Responsibilities and boundaries

This module describes and configures environments; `OrchardEnv` is not a
running simulator. `benchmark/` owns recipes/YAML defaults, `asset_manager/`
owns sampling, and `ext/` owns physical implementations and execution.
`pipeline/` owns episode selection, reset/settling, stepping, and results.
See the [benchmark guide][benchmark-guide] for registered builds and the
[task components guide][components-guide] for instruction, action, and
validator mechanisms. Robot profiles and policy bindings are supplied here;
`controllers/`, `contracts/`, and `policy/` implement or consume them.

## Architecture and lifecycle

The three providers have distinct responsibilities:

- [SceneBase][scene-base]: backgrounds, environment count/spacing, simulation
  clocks, and viewer settings.
- [EmbodimentBase][embodiment-base]: robot/camera assets, observations,
  actions, reset/recording fragments, robot metadata, and policy bindings.
- [TaskBase][task-base]: assets, roles, reset behavior, instruction context,
  and validator composition.

They expose `get_assets_cfg()`, `get_observation_cfg()`, `get_action_cfg()`,
`get_event_cfg()`, and `get_record_terms()`. [EnvBuilder][builder] merges their
fragments; scene-level simulation settings come from the scene interface.

```text
benchmark recipe or direct construction
  -> scene + embodiment + task
  -> OrchardEnv.to_isaac_env_cfg()
  -> EnvBuilder: convert assets and merge fragments
  -> IsaacManagerBasedEnvCfg
  -> IsaacEnvContextManager in ext/: create and run the simulation
```

[OrchardEnv][orchard-env] holds these components and recording settings.
Read it and `EnvBuilder` first, then the provider closest to the change.
[PlaneTableScene][plane-scene], [Franka][franka], and [PickTask][pick-task]
provide concrete examples without requiring a second environment-building path.

## Change routing and reuse

| Intended change | Change here; reuse first |
| --- | --- |
| Existing task parameters or randomization | Benchmark YAML, existing template parameters, and [shared reset models][task-params]. |
| Background, support, or light | Scene `assets` with `CustomAssetSpec`; specialize a scene when construction changes. See [the workbench scene][workbench]. |
| Task-object data or conversion | [Asset specs][asset-specs], `to_isaac_cfg()`, and [TaskAssets][task-assets]; keep sampling in the asset manager. |
| Roles, instructions, or success criteria | Task template plus shared task components. Start with [TaskBase][task-base] and [PickTask][pick-task]. |
| Robot, camera, or gripper | Existing embodiment, profile, schema, and camera configs. See [Franka Panda][franka] and [Panda Droid][panda-droid]. |
| Relationships resampled per episode | [SpatialTask][spatial-task]. |
| Observations or recording | Owning provider's `get_observation_cfg()` / `get_record_terms()`, then `OrchardEnv.configure_recording()`. |

## Development workflows

### Task behavior

1. Check the existing template and YAML before adding a class. Reuse available
   parameters and reset terms; referenced light/texture assets must exist in
   the scene. The benchmark definition handles configuration-based assembly.
2. For new task semantics, extend a template or implement `TaskBase`. Declare
   roles and implement the required event, candidate, and validator hooks;
   provide instruction context when needed. Retain applicable base asset,
   observation, and record fragments.
3. Compose primitives from `task_components/` and `ext/`. Task criteria
   belong in the template; reusable new measurements or executors belong in
   their component modules. Wire the result into the existing benchmark build
   path, using its guide for registration and synthesis-plan requirements.

### Scenes and assets

1. Use the scene's existing `assets` argument for extra background assets.
   `CustomAssetSpec` wraps a ready-made Isaac cfg; reuse existing rigid-object
   and articulation specs before introducing another conversion path.
2. Specialize a scene when background construction or simulation/viewer
   behavior changes. [RoomTableWorkbenchScene][workbench] is a small example.
   Register a new YAML-selectable scene in [benchmark/base.py][benchmark-base].
3. Extend the owning asset spec for new reusable data/conversion behavior.
   Preserve shared templates through copies, as articulation conversion does;
   keep physical asset implementation in `ext/`.

### Embodiments and cameras

1. Start with a complete embodiment closest to the topology. A directory with
   only `cfg.py` does not supply the control, observation, manipulator, and
   policy interfaces needed by synthesis/evaluation.
2. Keep file responsibilities aligned: `cfg.py` for physical configuration,
   `embodiment.py` for provider fragments, `camera_cfgs.py` for cameras,
   `profile.py` for anatomy/TCP/gripper/planner metadata, and `schema.py` for
   policy bindings. Use [embodiment_profile.py][profiles] for shared contracts;
   inspect Panda Droid's camera overrides before adding another mechanism.
3. Register a new YAML-selectable embodiment in `benchmark/base.py`. Check
   benchmark action-plan compatibility separately. A camera change may affect
   asset configuration, observations, transforms, policy slots, and records;
   a robot change also needs action/profile/validator integration checks.

### Observations and recording

1. Add fragments to the data's owner: background in the scene, robot/cameras
   in the embodiment, task objects/metadata in the task. Reuse `ext/` terms,
   retain applicable base terms, and align source keys, frames, and bindings.
2. Call `configure_recording(controller=...)` before converting `OrchardEnv`
   to an Isaac cfg; use `disable_recording()` to restore the NoOp controller.
   The pipeline remains responsible for recording orchestration and results.

## Contracts and invariants

- Asset identity: local `AssetSpec.name` has no `/`; `scene_name` combines
  namespace/name and keys `env.scene`, not a USD prim path. Defaults are
  `objects` for task assets, `robots` for robots, and `background` for extra
  scene assets. Use the namespaced specs held by the initialized provider.
- Role stages: `RoleSpec` declares the contract, `TaskAssets` holds build-time
  candidates, and `RoleRegistry` holds episode targets. The first sampled
  object is not necessarily the active target; reset, instructions, actions,
  and scoring must use the same binding.
- Composition: the builder rejects duplicate assets within a namespace,
  duplicate observation groups, and duplicate action/event/record term names.
  It does not recursively merge the same observation group from two providers.
  Table scenes explicitly allow external assets to override their own defaults;
  use that provider-level mechanism rather than relying on merge order.
- Robot interfaces: joints/bodies, TCP transforms, gripper values, action
  configs, observations, and policy bindings must describe the same robot.
  Reuse embodiment command translation and profiles; adding a USD alone does
  not establish compatibility with executors or validators.
- Clocks and recording: the scene supplies physics/render/step rates. The
  builder assigns step-mode images `render_fps` and other state/transform
  terms `step_fps`; non-step modes retain their settings. Recording defaults
  to a NoOp controller even when the generated cfg contains record terms.

## On-demand paths

- Articulated tasks: [ArticulatedTaskBase][articulated-task] reuses metadata
  for semantic joint/operation targets. Physical component resolution and
  validator internals are covered by the task components guide.

## Validation and further reading

Start with coverage for the behavior changed:

- Assembly, recording, and clocks: [test_env_builder.py][builder-tests].
- Asset conversion and candidate grouping: [asset tests][object-tests] and
  [orchard_env tests][task-tests].
- Robot actions/profiles/context: [test_joint_command.py][joint-tests],
  [test_manipulator_info.py][profile-tests], and [policy tests][policy-tests].
- Task reset/instruction/scoring: [orchard_env tests][task-tests].

Example focused selection, from the repository root:

```bash
pytest -c tests/pytest.ini \
  tests/python/robo_orchard_sim_ut/orchard_env/test_env_builder.py \
  tests/python/robo_orchard_sim_ut/orchard_env/test_joint_command.py
```

These tests load the Isaac suite's launcher fixture even for configuration
checks; follow root `AGENTS.md` for setup and test quality. Reuse
[simple_orchard_env_example.py][env-example] for build/convert/reset/step;
its current launcher needs an active X display and its resolver does not load
splits. For changes to physical behavior, also exercise the intended pipeline:
configuration tests alone do not verify control, placement, or task success.

[benchmark-guide]: benchmark.md
[components-guide]: task_components.md
[scene-base]: ../../robo_orchard_sim/orchard_env/scene/scene_base.py
[embodiment-base]: ../../robo_orchard_sim/orchard_env/embodiments/embodiment_base.py
[task-base]: ../../robo_orchard_sim/orchard_env/task_templates/task_base.py
[builder]: ../../robo_orchard_sim/orchard_env/env_builder/builder.py
[orchard-env]: ../../robo_orchard_sim/orchard_env/orchard_env.py
[plane-scene]: ../../robo_orchard_sim/orchard_env/scene/plane_table_scene.py
[franka]: ../../robo_orchard_sim/orchard_env/embodiments/franka_panda/
[pick-task]: ../../robo_orchard_sim/orchard_env/task_templates/pick_task.py
[task-params]: ../../robo_orchard_sim/orchard_env/task_templates/task_params.py
[workbench]: ../../robo_orchard_sim/orchard_env/scene/room_table_workbench_scene.py
[asset-specs]: ../../robo_orchard_sim/orchard_env/assets/object_spec.py
[task-assets]: ../../robo_orchard_sim/orchard_env/assets/task_assets.py
[panda-droid]: ../../robo_orchard_sim/orchard_env/embodiments/panda_droid/
[spatial-task]: ../../robo_orchard_sim/orchard_env/task_templates/spatial_task.py
[benchmark-base]: ../../robo_orchard_sim/benchmark/base.py
[profiles]: ../../robo_orchard_sim/orchard_env/embodiments/embodiment_profile.py
[articulated-task]: ../../robo_orchard_sim/orchard_env/task_templates/articulated/base.py
[builder-tests]: ../../tests/python/robo_orchard_sim_ut/orchard_env/test_env_builder.py
[object-tests]: ../../tests/python/robo_orchard_sim_ut/orchard_env/assets/test_object_spec.py
[task-tests]: ../../tests/python/robo_orchard_sim_ut/orchard_env/
[joint-tests]: ../../tests/python/robo_orchard_sim_ut/orchard_env/test_joint_command.py
[profile-tests]: ../../tests/python/robo_orchard_sim_ut/orchard_env/test_manipulator_info.py
[policy-tests]: ../../tests/python/policy/
[env-example]: ../../examples/manipulation-app/scripts/simple_orchard_env_example.py
