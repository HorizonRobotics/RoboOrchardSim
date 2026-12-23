# Controllers Module Guide

`robo_orchard_sim/controllers/` adapts differential inverse kinematics and
cuRobo trajectory planning to RoboOrchard robots and Isaac state. It produces
joint-space goals or trajectories consumed by existing control and atomic
action paths, rather than deciding task sequences or success.

## Responsibilities and boundaries

This module owns solver/planner integration. Robot anatomy, TCP transforms,
gripper values, and planner presets belong to embodiments in
[orchard_env][orchard-guide]. Target generation, pick/place sequencing, arm
selection, and playback belong to [task_components][components-guide].
[ext][ext-guide] owns live articulations and simulation execution. Keep a
task-specific approach or new robot configuration out of generic solver code
when existing profiles and executor parameters can express it.

## Architecture and lifecycle

There are two control paths, not one interchangeable backend:

- [IsaacDifferentialIKController][differential] resolves an articulation's
  joints/body and exposes its state/Jacobian to the core differential IK
  controller. `set_goal()` accepts a root-frame body goal; omitting either
  position or orientation retains that component's current value.
- [ArticulationJointCuroboTrajPlanner][planner] constructs motion generation,
  kinematics, and IK solvers from typed robot/planner configuration. It exposes
  pose/joint planning, FK/IK, collision-world updates, and object attachment.
  [mixin.py][mixin] defines the planner interface and result containers.

```text
embodiment RobotInfoCfg + planner config
  -> ManipulatorBindingContext creates/reuses a planner
  -> executor resolves runtime joints and generates a target
  -> planner solves IK / joint-space or end-effector trajectory
  -> JointStateTrajetory -> executor adds gripper commands -> playback
```

Follow [the Franka profile][profile] and [BaseExecutor][executor] for the
planner boundary. The active motion generator is `MotionGenEx`, imported from
[curobo_ext.py][curobo-ext]; upstream integration changes must follow that
actual import path. Specialized helper classes are not necessarily used merely
because they exist in the file.

## Change routing and reuse

| Intended change | Change here; reuse first |
| --- | --- |
| Add a robot or adjust joints/TCP/gripper geometry | Embodiment cfg/profile and kinematics configuration; see [shared planner presets][presets]. |
| Change an approach, target, or demonstration | Pose generators/executor configs and benchmark plan, not controller internals. |
| Tune seeds, interpolation, limits, or solver options | Existing typed `MotionGenCfg`, `IKSolverCfg`, and plan configuration in [curobo.py][planner]. |
| Add a planner implementation | [ArticulationJointTrajPlannerMixin][mixin] and existing result/failure contracts. |
| Change Isaac collision-world extraction or attachment | Existing world-update and attach/detach APIs; verify the active USD helper. |
| Change Jacobian/body handling | [differential_ik.py][differential], preserving fixed/free-base adaptation. |
| Integrate an upstream cuRobo behavior change | [curobo_ext.py][curobo-ext] plus the wrapper that constructs/calls it. |

## Development workflows

### Configure an existing robot/planner path

1. Start with a working embodiment profile. Align planner joint order, base/EE
   links, collision geometry, retract state, and TCP conversion with the live
   articulation. Prefer profile-specific presets to changing global defaults.
2. Tune existing solver configuration before adding another wrapper. Inspect
   both the exposed field and the constructor/call that forwards it; adding a
   config field alone does not make the planner use it.
3. Validate FK/IK, a reachable target, an unreachable target, and the intended
   executor. Planner success does not prove a valid grasp or task completion;
   that remains the validator's job.

### Extend solver or collision-world behavior

1. Preserve the existing planner interface and return types. Pose planning,
   joint-position planning, and direct IK use different entry points and need
   their own shape/failure checks. Reuse shared result conversion rather than
   inventing a second trajectory representation.
2. Use `update_world_from_isaacsim()` with the intended per-env reference prims
   and inclusion/exclusion filters. Keep robot links and carried objects out of
   the wrong obstacle set, and coordinate attachment/detachment with executor
   state. A world update and a solver reset are distinct operations.
3. Preserve planner ownership through `ManipulatorBindingContext`. `reset()`
   refreshes the world/solver state; `close()` releases large objects and is
   used when the owner discards cached planners. Avoid reconstructing GPU
   planners each control tick.

### Adapt differential IK

Reuse the current articulation lookup and Jacobian conversion when adding a
new body/joint selection or controller option. Fixed-base and free-base
articulations have different Jacobian indexing. Verify the selected body's
root-relative pose and the world-to-root Jacobian rotation before interpreting
an apparent solver failure as a tuning problem.

## Contracts and invariants

- Frames and quaternions are API-specific. Differential IK goals are in the
  articulation root frame, not world coordinates. The cuRobo EE planning entry
  takes `[x,y,z,qx,qy,qz,qw]`; `fk()` defaults to that order and supports
  `w_first=True`. Direct `ik()` passes the trailing quaternion directly to
  cuRobo, using its scalar-first convention. Reuse executor conversions and
  inspect the exact candidate helper instead of assuming one universal order.
- `JointStateTrajetory` is the existing public spelling. Positions can be a
  batched tensor or a per-env tensor list; velocities follow compatible shape.
  Its `indices` are per-batch planning-success flags in these consumers, not
  joint IDs. Preserve partial-batch success and variable-length results.
- Empty/all-failed planning can raise `CannotFindTrajectoryError`; IK candidate
  selection can return NaN poses and `-1` indices for unreachable batches.
  These outcomes must not become executable targets accidentally.
- Start/goal joint tensors must use the configured planner order, batch, and
  device. Some start-limit validation/clamping paths can adjust state; preserve
  caller expectations when changing them.
- Collision reference frames, world lists, ignored prims, and attachment state
  are part of the planner's state. Do not equate an IK solution with a
  collision-aware executable trajectory. Executor `AvoidObs` currently falls
  back to its `Simple` path; check the caller before claiming another mode is
  exercised.

## Validation and further reading

Use [the differential IK test][ik-test] for live controller integration,
[manipulator-profile tests][profile-tests] for robot resolution, and
[resolver/manager tests][component-tests] for planner caching and playback
boundaries. These tests are complementary; fake planner coverage is not a
cuRobo collision/planning validation.

```bash
pytest -c tests/pytest.ini \
  tests/python/robo_orchard_sim_ut/controllers/isaac/test_ik.py
```

The selected test loads Isaac and requires the supported GPU/assets setup in
root `AGENTS.md`. For cuRobo changes, run an existing synthesis task with the
target robot and inspect trajectory, failed planning, frames, and task result.
There is limited dedicated live planner coverage here: state explicitly which
robot/mode/batch paths were actually exercised instead of treating adapter
tests or construction as proof of all planning behavior.

[orchard-guide]: orchard_env.md
[components-guide]: task_components.md
[ext-guide]: ext.md
[differential]: ../../robo_orchard_sim/controllers/differential_ik/differential_ik.py
[planner]: ../../robo_orchard_sim/controllers/curobo_planner/curobo.py
[mixin]: ../../robo_orchard_sim/controllers/curobo_planner/mixin.py
[curobo-ext]: ../../robo_orchard_sim/controllers/curobo_planner/curobo_ext.py
[profile]: ../../robo_orchard_sim/orchard_env/embodiments/franka_panda/profile.py
[presets]: ../../robo_orchard_sim/orchard_env/embodiments/planner_cfg.py
[executor]: ../../robo_orchard_sim/task_components/trajs_gen/base_executor.py
[ik-test]: ../../tests/python/robo_orchard_sim_ut/controllers/isaac/test_ik.py
[profile-tests]: ../../tests/python/robo_orchard_sim_ut/orchard_env/test_manipulator_info.py
[component-tests]: ../../tests/python/robo_orchard_sim_ut/task_components/
