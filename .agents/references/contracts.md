# Contracts Module Guide

`robo_orchard_sim/contracts/` defines shared payloads for joint commands,
policy observation bindings, and articulated operations. These types let
embodiments, policies, task components, and pipelines agree on identity and
data shape without importing each other's implementations.

## Responsibilities and boundaries

This is the small shared-contract layer, not a policy adapter, simulator,
planner, or task registry. Import types from their defining modules;
`__init__.py` documents the boundary rather than re-exporting every symbol.
Concrete mappings belong to embodiments, canonicalization/codecs to `policy/`,
and execution to [pipeline][pipeline-guide] and the runtime. See
[orchard_env][orchard-guide] for robot integration and
[task_components][components-guide] for action/target consumers.

## Architecture and lifecycle

There are three independent contract surfaces:

- [joint_command.py][joint-command]: `UnifiedJointCommand` carries a batched
  tensor with explicit joint-column names; `EnvActionState` maintains complete
  environment action terms across partial updates.
- [policy_binding.py][policy-binding]: `PolicyBindingSchema` maps canonical
  camera/manipulator slots to raw observation keys and joint specifications.
  `CanonicalPolicyInput` carries the resulting input; `PolicyRequirement`
  declares broad model prerequisites.
- [articulated_operation.py][operations]: one shared typed operation vocabulary
  and supported-operation set for metadata, targets, reset, and scoring.

```text
embodiment schema + raw observations
  -> policy canonicalizer / compiled action layout
  -> CanonicalPolicyInput -> model adapter -> UnifiedJointCommand
  -> embodiment translation -> EnvActionState -> environment action terms
```

The schema describes bindings; it does not fetch observations or decode model
output. Follow [canonicalizer.py][canonicalizer], [action_layout.py][layout],
and [gripper_codec.py][gripper] for those consumers. Atomic executors can also
produce the same joint-command payload without passing through a policy.

## Change routing and reuse

| Intended change | Change here; reuse first |
| --- | --- |
| Bind an existing robot/camera to a model | Embodiment `schema.py` and existing `CameraBinding` / `ManipulatorBinding`; no new generic payload is needed. |
| Change model-specific images/actions | Policy adapter and codecs; preserve the canonical contract when it already expresses the data. |
| Add shared observation semantics | `policy_binding.py`, raw producer, canonicalizer, and policy requirements together. |
| Select, merge, or partially update joint targets | `UnifiedJointCommand.select()` / `merge()` and `EnvActionState`, not an unnamed tensor convention. |
| Add an articulated operation | The Literal and supported set, metadata validation, task candidates, reset, and validator consumers together. |

## Development workflows

### Change policy bindings or canonical inputs

1. First check whether existing slot mappings and optional fields express the
   requirement. A new camera or embodiment normally changes its concrete schema
   and adapter, not the shared models.
2. For a shared new field, update its producer, consumer, compatibility checks,
   and serialization boundary together. `CanonicalPolicyInput`
   deliberately contains open data; Pydantic construction alone does not verify
   that a camera modality, observation key, or action layout is available.
3. Exercise canonicalization and action-layout compatibility using the actual
   embodiment schema. Keep gripper representation, coupling, and scale in the
   established codec path; do not add robot-specific decode rules to contracts.

### Change joint-command behavior

1. Reuse compact-name expansion and named-column selection before changing the
   payload. Check both direct policy commands and commands merged by atomic
   action execution.
2. Preserve translation through embodiment action configs. For partial updates,
   initialize `EnvActionState` from the configured environment and overlay only
   supported terms; this keeps untouched actuators at their previous targets.
3. Test missing/duplicate names, batch mismatch, requested column order,
   overlapping merges, and partial updates. For non-position actions, revisit
   hold-state initialization: current joint positions are not necessarily the
   correct neutral action for every new term type.

## Contracts and invariants

- Joint identity travels with values: command tensors are two-dimensional
  `[batch, joint_dim]`, names are nonempty/unique, and their count matches the
  columns. These structural checks do not replace consumer-specific device,
  unit, or numerical-validity checks.
- Compact joint specs support explicit names and contiguous numeric ranges,
  not general regex expansion. `select()` returns requested order and errors
  on missing joints; `select_if_present()` returns `None` if any are absent.
- `merge()` requires matching batch sizes. The last command wins for an
  overlapping joint, while joint ordering follows first occurrence. Command
  composition is therefore not interchangeable with concatenating raw tensors.
- `EnvActionState` keys are configured environment action-term names, not robot
  joint names. Unknown update terms raise an error; its public snapshots clone
  tensors. `build_hold_position()` reads the action terms' resolved joint IDs.
- Camera slots and observation term names are distinct. Required modalities and
  metadata are enforced by canonicalization/compatibility consumers. A schema
  version string does not automatically implement a migration or compatibility
  policy for newly changed fields.
- Manipulator slot order defines compiled model action layout. Gripper policy
  dimensions need not equal physical finger-joint count; representation,
  coupling, and scale must remain consistent through encoding and decoding.
- Shared operation strings are semantic intent, not mechanical joint names or
  physical directions. Keep the typed vocabulary and runtime set aligned;
  adding a string alone does not implement its reset or success semantics.

## Validation and further reading

Use [canonicalizer][canonical-tests], [action-layout][layout-tests],
and [gripper-codec tests][gripper-tests] for policy bindings. Use
[joint-command tests][command-tests] for named commands and env updates;
[role-registry tests][role-tests] and [metadata tests][metadata-tests] cover
operation consumers.

```bash
pytest -c tests/pytest.ini \
  tests/python/policy/test_canonicalizer.py \
  tests/python/policy/test_action_layout.py \
  tests/python/policy/test_gripper_codec.py
```

These selected paths are outside the Isaac fixture subtree. Joint-command and
robot integration tests beneath `robo_orchard_sim_ut/` load its launcher;
follow root `AGENTS.md`. For binding/format changes, also exercise one producer
and one consumer, including any affected remote policy boundary. Keep simulator
imports and model-specific logic out of this shared layer.

[pipeline-guide]: pipeline.md
[orchard-guide]: orchard_env.md
[components-guide]: task_components.md
[joint-command]: ../../robo_orchard_sim/contracts/joint_command.py
[policy-binding]: ../../robo_orchard_sim/contracts/policy_binding.py
[operations]: ../../robo_orchard_sim/contracts/articulated_operation.py
[canonicalizer]: ../../robo_orchard_sim/policy/canonicalizer.py
[layout]: ../../robo_orchard_sim/policy/action_layout.py
[gripper]: ../../robo_orchard_sim/policy/gripper_codec.py
[canonical-tests]: ../../tests/python/policy/test_canonicalizer.py
[layout-tests]: ../../tests/python/policy/test_action_layout.py
[gripper-tests]: ../../tests/python/policy/test_gripper_codec.py
[command-tests]: ../../tests/python/robo_orchard_sim_ut/orchard_env/test_joint_command.py
[role-tests]: ../../tests/python/robo_orchard_sim_ut/task_components/test_role_registry.py
[metadata-tests]: ../../tests/python/robo_orchard_sim_ut/asset_manager/metadata/test_joint_operations.py
