# Benchmark Module Guide

`robo_orchard_sim/benchmark/` defines and registers manipulation benchmarks.
It combines task YAML, resolved assets, scenes, robot embodiments, and task
templates into `OrchardEnv` descriptions shared by data synthesis and policy
evaluation. Some tasks also provide default atomic action plans for synthesis.

Read this guide before developing in this module, then follow the source links
for the task and behavior you need to change.

## Responsibilities and entry points

- [base.py][base] defines `TaskDefinition`, the typed YAML configuration, and
  scene/embodiment registries and builders.
- [registration.py][registration] registers definitions by `namespace`,
  dispatches builds, and binds extra instruction assets when needed, including
  referents for absent-object instructions.
- [registry.py][registry] imports built-in task packages lazily before
  dispatching. Each package's `__init__.py` imports its definitions so their
  registration code runs.
- [__init__.py][public-api] exports the public runtime helpers:
  `build_task(...)` and `build_task_atomic_action_plan(...)`.
- `manipulation/<family>/` contains concrete definitions, `configs/`, and,
  where implemented, `action_plan.py`.

For task YAML generation, start in the sibling package
[`task_generation/`](../../robo_orchard_sim/task_generation/). It resolves
native queries, delegates ordered tasks to `benchmark/composite/`, and
validates generated configurations before publication.

Two abstractions have different jobs:

- `TaskDefinition` is the benchmark recipe: its namespace, default YAML,
  assembly method, and optional synthesis action plan.
- [TaskBase][task-base], under `orchard_env/task_templates/`, describes task
  assets, roles, observations, reset events, instruction context, and validator
  construction. Shared task behavior belongs in these templates and their
  supporting components.

`build_task()` returns an [OrchardEnv][orchard-env] description, not a running
simulator. `OrchardEnv.to_isaac_env_cfg()` delegates to [EnvBuilder][env-builder]
to merge scene, embodiment, and task configuration. A caller
then opens the actual environment through `IsaacEnvContextManager`.

## Task families and where to start

Unless noted otherwise, each namespace below has a same-named default YAML
under its family `configs/` directory. Additional YAML files are
configuration alternatives, not automatically registered tasks. The
definition files are the source of truth for registered names and defaults.

| Definition | Registered namespaces | Task template |
| --- | --- | --- |
| [semantic_pick/pick_env.py][semantic-pick] | `pick_category`, `pick_attribute` | `PickTask` |
| [place_a2b/place_a2b_env.py][place-a2b] | `place_a2b` | `PlaceA2BTask` |
| [exclusion/exclusion_env.py][exclusion] | `exclusion` | `ExclusionTask` |
| [spatial_relation/spatial_relation_env.py][spatial-relation] | `spatial_directions`, `spatial_near_far` | `SpatialTask` |
| [stack_cubes/stack_cubes_env.py][stack-cubes] | `stack_cubes` | `StackCubesTask` |
| [affordance/affordance_env.py][affordance] | `affordance` | `AffordanceTask` |
| [joint_direction/joint_direction_env.py][joint-direction] | `joint_direction` | `JointDirectionTask` |
| [open/open_env.py][open] | `open` | `JointOpenTask` |
| [close/close_env.py][close] | `close` | `JointCloseTask` |

Use `semantic_pick` or `place_a2b` to understand normal resolver-backed
assembly. Follow the family-specific implementation for these differences:

- `exclusion` requires a caller-supplied YAML with a `generated_usd` scene
  and explicit goals. It has no default YAML.
- `spatial_relation` resolves assets from YAML and samples their relative
  placements per episode. Use `spatial_directions` for direction-based picks
  and `spatial_near_far` for distance-based picks.
- `stack_cubes` resolves one rigid-object prototype under `members`, creates
  four colored members, and uses the episode's ordered role binding for its
  action plan.

## Configuration and build lifecycle

The main path is:

```text
task namespace + optional YAML override + seeded AssetResolver
  -> registry bootstrap and registered TaskDefinition lookup
  -> definition.build(): resolve assets, scene, embodiment, instruction, params
  -> OrchardEnv description, with instruction assets bound when needed
  -> to_isaac_env_cfg(): merge configuration through EnvBuilder
  -> caller manages episode roles, simulation execution, and results
```

The YAML schema in `base.py` has six top-level sections:

- `scene`: registered scene type, environment count/spacing, simulation and
  rendering rates, and scene-specific `params`.
- `embodiment`: registered robot type, initial pose/joints/noise, and
  embodiment-specific `params`.
- `instruction`: registered template, fixed/variant wording, actor description
  mode, and optional attribute name.
- `asset_configs`: role-keyed requests interpreted by [AssetResolver][resolver],
  including filters, splits, dependent candidates, or explicit asset paths.
- `task`: a `params` mapping validated by the selected task template's
  parameter class, such as reset and randomization settings.
- `record`: independent recording rates for images and other data.

The former `spatial_pick` task and fixed layout JSON replay were removed.
Task YAMLs with a top-level `layout` key are rejected. Start with one of
the spatial-relation task YAMLs instead of renaming an old config.

The task namespace chooses the definition class. A `config_path` override
selects the YAML for that build only; it neither changes the namespace nor
merges with the default YAML. Missing scene, embodiment, or instruction
sections fall back to definition class attributes. Current built-in
definitions require an `AssetResolver`; ordinary resolver-backed definitions
also require `asset_configs`.

Generated-USD-only definitions whose scene and instance bindings are supplied
by the caller, such as `composite` and `sorting`, require an explicit
`config_path` instead of shipping a default tied to external assets. See the
[sorting task and evaluation example][sorting-design].

Relative YAML paths resolve against the definition module's directory.
Prefer an absolute path for a caller-provided override. `usd_path` values
resolve relative to the selected YAML after environment-variable expansion;
unresolved variables raise an error. Other path fields have their own handling:
for example, `stack_cubes` explicitly resolves `interaction_path`.

## Relationships with other modules

Paths in this table are relative to `robo_orchard_sim/`.

| Module | Responsibility at the benchmark boundary |
| --- | --- |
| `asset_manager/` | Owns asset indexing, metadata filters, splits/snapshots, and seeded resolution. Benchmark definitions consume resolved specs. |
| `orchard_env/assets/` | Represents resolved assets and role candidate groups through `TaskAssets` and asset specs. |
| `orchard_env/scene/`, `orchard_env/embodiments/` | Supply backgrounds, simulation settings, robots, cameras, observations, and control interfaces selected by YAML. |
| `orchard_env/task_templates/` | Owns reusable task behavior, role contracts, reset events, instruction context, and validator construction. |
| `orchard_env/env_builder/` | Merges scene, embodiment, and task into an Isaac environment configuration. |
| `task_components/` | Supplies instruction templates, role binding/selection, atomic executors, motion generation, and validation primitives. |
| `ext/` | Provides Isaac-facing configuration wrappers, assets, environment execution, and runtime managers used by the assembled task. |
| `pipeline/data_synthesis/`, `pipeline/evaluator/` | Consume benchmark definitions; own execution loops, recording orchestration, and run results. |

Read [single_task.py][synthesis] for synthesis integration and
[evaluator.py][evaluator] for policy evaluation integration. Both create
seeded resolvers and call the benchmark builder. Synthesis additionally asks
the benchmark for an action plan; evaluation drives the task with a policy.

Episode targets are selected through [RoleRegistry][roles]. In synthesis, role
bindings are selected before generating the action plan and passed into
`env.reset(...)`; validator construction receives the same registry. In
evaluation, episode roles are bound before reset and shared with instruction
and validator context. Changes must preserve agreement between the selected
target, reset behavior, rendered instruction, executed actions, and scoring.

## Development workflow

### Adjust configuration or add a variant

Sampled semantic pick tasks with `instruction.attribute_name: color`
automatically require `filter.single_color: true` for indexed assets in
every role, including distractors. This applies to direct, OR, and NOT;
NOT's in-scope and out-of-scope groups inherit the restriction. Assets with
missing, empty, or multiple color labels are excluded before sampling.
Distractors may share a color with each other: OR/NOT accepts every object
in a valid color group. The shipped direct configuration keeps distractors
color-disjoint from the pick anchor via `differ: [color]`. Insufficient
candidate pools retain the resolver's normal errors. Fixed scenes and direct
USD path overrides are not filtered.

1. Read the family's definition, default YAML, task template, and relevant
   tests. Check whether the existing namespace and template already express
   the desired behavior.
2. For configuration-only changes, edit the intended YAML or pass a separate
   YAML through `config_path`. Reuse the existing scene, embodiment, asset
   resolver, instruction, and task parameters where applicable.
3. If the variant needs its own stable namespace and default, register a
   definition for it. Existing families such as `semantic_pick` use a shared
   base and a small class factory for configuration-only task variants.
4. Verify asset eligibility and splits, required roles, instruction placeholders,
   reset settings, and compatibility with the chosen embodiment and plan.

### Add a task family or new task behavior

1. Identify which behavior belongs in an existing task template. Add or extend
   a template under `orchard_env/task_templates/` when roles, reset semantics,
   instruction context, or success criteria change; reusable primitives belong
   in `task_components/`.
2. Add the family definition under `benchmark/manipulation/`. Ship a default
   YAML and set the class `config_path` unless the task is generated-USD-only
   and requires caller-supplied scene bindings. Define a unique `namespace`,
   implement `build(resolver=None, config_path=None)`, and register with
   `register_task` from `registration.py`.
3. Export/import the definition in the family's `__init__.py`. For a new
   family, also add its import to `_bootstrap_task_definitions()` in
   `registry.py`. A YAML file or directory alone does not register a task.
4. If synthesis is needed, implement `build_atomic_action_plan(...)`, usually
   delegating to the family's `action_plan.py`. Return executor configurations
   and use the provided episode role registry for target selection.
5. Add focused behavioral coverage and exercise the task through the public
   builder and its intended pipeline. Update this guide if task navigation or
   module responsibilities change.

### Change robot or action-plan support

Scene and embodiment implementations live in `orchard_env/`; their registered
YAML names are wired in `base.py`. Changing `embodiment.type` is sufficient
only when the selected task and action plan support that embodiment's
manipulator interfaces.

The pick, place-a2b, and spatial-relation plans currently support
`dualarm_piper`, `dualarm_piperx`, `franka_panda`, and `panda_droid`.
Stack-cubes plans support `franka_panda` and `panda_droid` and require bound
`members` roles. Check the relevant `action_plan.py` for exact requirements.

`affordance`, `joint_direction`, `open`, and `close` currently inherit the empty
default action plan. They can be constructed for evaluation, but the
single-task synthesis runner rejects an empty plan. Environment construction
and synthesis support are separate capabilities.

## Validation and further reading

Start with [benchmark tests][benchmark-tests], including configuration,
resolver-to-task assembly, spatial tasks, and stack-cubes plans. Shared
definition/scene/embodiment coverage also lives in
[orchard_env/test_task_definition.py][definition-tests]; template behavior is
covered by adjacent tests under `tests/python/robo_orchard_sim_ut/orchard_env/`.

From the repository root, an example focused selection is:

```bash
pytest -c tests/pytest.ini \
  tests/python/robo_orchard_sim_ut/benchmark/test_task_definition_config.py \
  tests/python/robo_orchard_sim_ut/orchard_env/test_task_definition.py
```

These paths load [the Isaac suite's conftest.py][isaac-fixture], which launches
Isaac with cameras and a virtual display even for configuration-oriented
tests. Use the supported Isaac environment and asset configuration; see
[tests/Makefile][test-makefile] for `ORCHARD_CI` and `NV_ASSET_ROOT_DIR` setup.
Select family/template tests according to the behavior changed. Follow the
root `AGENTS.md` for test quality and repository-wide checks.

For runtime validation, reuse [simple_orchard_env_example.py][env-example] to
build, convert, reset, and step the task. It requires `--task` and an asset
root via `--asset-root` or `ORCHARD_ASSET_LIBRARY`; `--config` selects an
override. The script currently uses `virtual_display=False`, so provide an
active X display as required by the root guidelines. Its resolver does not
load splits; split-dependent configs need a split-aware caller.

Use [data_synthesis_example.py][synthesis-example] for a small seeded synthesis
run when the task has a compatible plan, and [eval_policy.py][eval-example]
for policy evaluation. These paths test more than assembly: inspect target
selection, instruction text, execution, and validator results together.
Only report runtime behavior as verified when the corresponding run was
actually performed.

[base]: ../../robo_orchard_sim/benchmark/base.py
[registration]: ../../robo_orchard_sim/benchmark/registration.py
[registry]: ../../robo_orchard_sim/benchmark/registry.py
[public-api]: ../../robo_orchard_sim/benchmark/__init__.py
[task-base]: ../../robo_orchard_sim/orchard_env/task_templates/task_base.py
[orchard-env]: ../../robo_orchard_sim/orchard_env/orchard_env.py
[env-builder]: ../../robo_orchard_sim/orchard_env/env_builder/builder.py
[semantic-pick]: ../../robo_orchard_sim/benchmark/manipulation/semantic_pick/pick_env.py
[place-a2b]: ../../robo_orchard_sim/benchmark/manipulation/place_a2b/place_a2b_env.py
[exclusion]: ../../robo_orchard_sim/benchmark/manipulation/exclusion/exclusion_env.py
[spatial-relation]: ../../robo_orchard_sim/benchmark/manipulation/spatial_relation/spatial_relation_env.py
[stack-cubes]: ../../robo_orchard_sim/benchmark/manipulation/stack_cubes/stack_cubes_env.py
[affordance]: ../../robo_orchard_sim/benchmark/manipulation/affordance/affordance_env.py
[joint-direction]: ../../robo_orchard_sim/benchmark/manipulation/joint_direction/joint_direction_env.py
[open]: ../../robo_orchard_sim/benchmark/manipulation/open/open_env.py
[close]: ../../robo_orchard_sim/benchmark/manipulation/close/close_env.py
[sorting-design]: ../../docs/feature/specs/2026-12-02-unordered-placement-goals-evaluation-design.zh-CN.md
[resolver]: ../../robo_orchard_sim/asset_manager/resolver/asset_resolver.py
[roles]: ../../robo_orchard_sim/task_components/role_registry.py
[synthesis]: ../../robo_orchard_sim/pipeline/data_synthesis/single_task.py
[evaluator]: ../../robo_orchard_sim/pipeline/evaluator/evaluator.py
[benchmark-tests]: ../../tests/python/robo_orchard_sim_ut/benchmark/
[definition-tests]: ../../tests/python/robo_orchard_sim_ut/orchard_env/test_task_definition.py
[isaac-fixture]: ../../tests/python/robo_orchard_sim_ut/conftest.py
[test-makefile]: ../../tests/Makefile
[env-example]: ../../examples/manipulation-app/scripts/simple_orchard_env_example.py
[synthesis-example]: ../../examples/manipulation-app/scripts/data_synthesis_example.py
[eval-example]: ../../examples/manipulation-app/scripts/eval_policy.py
