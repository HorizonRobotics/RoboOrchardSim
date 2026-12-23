# Task Components Module Guide

`robo_orchard_sim/task_components/` provides reusable instructions, episode
role bindings, atomic-action execution, and scene-based validators. Tasks and
pipelines compose these mechanisms to describe, act on, and score the same
targets. Use the change-routing table to find an existing extension point.

## Responsibilities and boundaries

This module owns shared mechanisms. Task templates in `orchard_env/` own
candidate eligibility, instruction context, and task-specific scoring;
`benchmark/` owns task recipes and synthesis sequences; `pipeline/` owns
selection, reset/settling, execution loops, and results. See the
[orchard environment][orchard-guide] and [benchmark][benchmark-guide] guides
for those layers. Robot profiles come from embodiments, asset metadata from
`asset_manager/`, motion planners from `controllers/`, and runtime sensors and
environments from `ext/`.

## Architecture and lifecycle

The main paths share episode target identity but have different jobs:

```text
task candidates -> selector -> RoleRegistry
  |-> task instruction context -> InstructionWrapper -> text
  |-> benchmark executor configs -> AtomicActionManager -> joint commands
  `-> ValidatorContext

task physical scope -> checkers -> MetricStore -> selectors -> ValidatorOutput
```

[The pick plan][pick-plan] demonstrates executor composition and shared arm
selection. [PickTask][pick-task] demonstrates instruction actors and validator
composition. Follow [the synthesis runner][synthesis] to see their integration:

- Executors plan when ready; `manager.get_action(env)` plays the trajectories.
  The embodiment translates joint commands into inputs for `env.step()`.
- `Validator.evaluate()` runs scene checkers, updates metrics, then evaluates
  task criteria. It is also used during policy evaluation without an atomic
  action plan. Measurements and task scoring remain separate.

## Change routing and reuse

| Intended change | Change here; reuse first |
| --- | --- |
| Which target is selected | Task candidate API plus [selector.py][selector] and [RoleRegistry][roles]; do not add another selection loop. |
| Wording or actor descriptions | [InstructionWrapper / InstructionActor][instructions], [registered payloads][templates], and the task's instruction context. |
| Demonstration order or parameters | Benchmark plans composed from existing [executor configs][executors]; see the [pick plan][pick-plan]. |
| Approach, retreat, or motion target | [PoseGenerator configs][poses] before adding an executor. |
| A new atomic primitive | [BaseExecutor / BaseExecutorCfg][executor-base] and the existing [AtomicActionManager][manager]. |
| Milestones or success conditions | Task `build_validator()` using existing [metric selectors][metrics] and [Validator][validator]. |
| A new physical measurement | [SceneChecker / SceneMetrics][checkers] plus existing physical-entity helpers; keep the rubric in the task. |
| Recorded instructions or counterfactual behavior | Use the on-demand paths below; these have additional metadata/lifecycle requirements. |

## Development workflows

### Instructions

1. For wording changes, edit/register a payload with `fixed`, `variants`, and
   optional role-keyed `actor_descriptions`. Select it through the benchmark's
   instruction configuration.
2. New actor/context data belongs in the task's `build_instruction_context()`;
   reuse `InstructionActor` constructors for runtime assets, registry UUIDs,
   and attributes. Render through `InstructionWrapper`, including
   `render_with_actor_descriptions()` when recording role descriptions.
3. Keep wording selection (`template_seed`) separate from caption selection
   (`actor_description_seed`). `raw`/`seen`/`unseen` describes caption modes,
   not dataset splits; seen/unseen modes need a seed and a nonempty caption
   pool. Check missing placeholders/captions and rendering after rebinding.

### Actions and motion

1. Adjust a benchmark plan or existing executor parameters for sequence,
   gripper, approach, or placement changes. Use a `PoseGenerator` for a new
   target calculation; return a `MotionPose` using its frame/shape contract.
2. Add an executor only for a new atomic operation: implement
   `BaseExecutor.plan(env, context)`, pair it with a config using `class_type`,
   export it, and return `Trajectories` with planning success and the resolved
   manipulator. Reuse shared planning/conversion helpers and asset interaction
   metadata. `ObjectInfo.name` is a concrete scene name resolved from the role.
3. Reuse [manipulator resolvers][manipulators] and embodiment profiles rather
   than constructing planners in the recipe or control tick. Test planning
   failure, command ordering, sequence reset, and different trajectory lengths.
   Check actual mode support: `AvoidObs` currently falls back to `Simple`.

### Scoring and physical checks

1. First compose existing checkers and selectors in the task's
   `build_validator()`. Use `RoleScope.from_task(task)`, a `MetricStore`, and
   `ValidatorContext.from_embodiment(...)`; pass context, suite, and store
   together to `Validator`. Capture settled initial states when needed.
2. Task thresholds, dependencies, and success/progress subsets belong in the
   rubric. Reuse bound-role, role-pair, boolean, joint, and dwell selectors.
   Independent diagnostics need separate stateful selector instances so they
   cannot advance scoring dwell counters.
3. A new measurement implements `SceneChecker.evaluate(...) -> SceneMetrics`
   and `reset()`, reporting facts across the relevant scope. The checker suite
   rejects duplicate metric names within a domain. Check fact values, criterion
   gating, rebinding, and reset independently.

## Contracts and invariants

- Identity and scope: `TargetRef` carries scene and joint/operation intent,
  not live poses. `RoleRegistry` holds per-env `one`/`many` episode bindings;
  [RoleScope][scope] covers the wider valid physical candidate domain. Share
  the episode binding across reset, instructions, plans, and validators. Keep
  candidate order and explicit role-derived selection seeds reproducible.
- Facts and time: `MetricStore.current` is the latest observation;
  `accumulated` ORs boolean history, not numeric time series. Dwell requires
  consecutive current observations; normal validator criteria latch once
  reached. Use entity-aware composition when stages must concern the same
  object, rather than combining facts from different candidates.
- Execution versus success: manager `COMPLETED` means trajectory playback
  finished. Task success comes from `ValidatorOutput`; inspect failed-action
  status as well as busy/pending state.
- Motion interfaces: return one trajectory per env, with arm columns followed
  by gripper columns in resolved joint order. Pose values use quaternion order
  `(qw, qx, qy, qz)`; `MotionPose` poses are robot-base-relative. Reuse frame
  and TCP conversion helpers. Manager output maps robots to
  `UnifiedJointCommand`, which requires embodiment translation before stepping.
- State lifecycle: [bound manipulator resolution][manipulators] pins arm choice
  for related actions. Manager `reset_sequence()` replays registered actions;
  `clear()` removes the plan. Both normally retain planners;
  `clear(clear_planner_instances=True)` also closes/discards them. Custom
  stateful criteria/checkers must expose and propagate reset; role bindings
  and captured scene states are managed separately by the caller.

## On-demand paths

- Recorded instructions: reuse [MCAP rendering][mcap] and
  [the existing CLI][render-cli]. Supported actor extraction uses recorded
  pick/place role bindings when present; arbitrary context or many-target
  templates need explicit extraction support.
- Counterfactuals: [instruction helpers][cf-instructions] resolve template
  conditions and non-spawned referents; task templates supply the rubric.
  [CounterfactualValidator][cf-validator] observes the full horizon and decides
  success in `finalize()`. The evaluator supports this lifecycle; single-task
  synthesis rejects it. Use its stage tracker for same-entity ordered behavior.
- Articulations/contact: reuse [physical-entity resolution][physical] for
  semantic joint, interaction-body, and outcome-body mapping, and
  [ContactBinding][contacts] for embodiment-provided finger sensors. Contact,
  opposing-force grasp, and closed-gripper state are different observations.

## Validation and further reading

Start with existing coverage for the behavior changed:

- Selection, binding, context, manager scheduling, and planner lifecycle:
  [task_components tests][component-tests].
- Captions, templates, and recording metadata:
  [instruction tests][instruction-tests] and [CLI tests][render-tests].
- Metric history, scoring, dwell, and diagnostics:
  [scene metrics][metric-tests] and [scene validator][validator-tests].
- Physical and counterfactual behavior:
  [checker tests][checker-tests] and [counterfactual tests][cf-tests].

Example standalone selection, from the repository root:

```bash
pytest -c tests/pytest.ini \
  tests/python/test_scene_metrics.py \
  tests/python/test_scene_validator.py
```

Tests under `robo_orchard_sim_ut/` load its Isaac launcher fixture, including
those using fake assets/planners. Follow root `AGENTS.md` for setup and test
quality. For changes to live planning, sensors, frames, or scoring, also
exercise the intended pipeline and inspect physical behavior and validator
results together; configuration/mock coverage alone does not establish them.

[orchard-guide]: orchard_env.md
[benchmark-guide]: benchmark.md
[pick-plan]: ../../robo_orchard_sim/benchmark/manipulation/semantic_pick/action_plan.py
[pick-task]: ../../robo_orchard_sim/orchard_env/task_templates/pick_task.py
[synthesis]: ../../robo_orchard_sim/pipeline/data_synthesis/single_task.py
[selector]: ../../robo_orchard_sim/task_components/selector.py
[roles]: ../../robo_orchard_sim/task_components/role_registry.py
[instructions]: ../../robo_orchard_sim/task_components/instructions/base.py
[templates]: ../../robo_orchard_sim/task_components/instructions/registry.py
[executors]: ../../robo_orchard_sim/task_components/trajs_gen/executors/
[poses]: ../../robo_orchard_sim/task_components/trajs_gen/pose_generator.py
[executor-base]: ../../robo_orchard_sim/task_components/trajs_gen/base_executor.py
[manager]: ../../robo_orchard_sim/task_components/trajs_gen/atomic_action_manager.py
[metrics]: ../../robo_orchard_sim/task_components/validators/metrics.py
[validator]: ../../robo_orchard_sim/task_components/validators/base.py
[checkers]: ../../robo_orchard_sim/task_components/validators/checkers.py
[manipulators]: ../../robo_orchard_sim/task_components/trajs_gen/manipulator_resolver.py
[scope]: ../../robo_orchard_sim/task_components/validators/role_scope.py
[mcap]: ../../robo_orchard_sim/task_components/instructions/mcap_render.py
[render-cli]: ../../scm/render_instructions.py
[cf-instructions]: ../../robo_orchard_sim/task_components/instructions/counterfactual.py
[cf-validator]: ../../robo_orchard_sim/task_components/validators/counterfactual.py
[physical]: ../../robo_orchard_sim/task_components/validators/physical_entity.py
[contacts]: ../../robo_orchard_sim/task_components/validators/contact_binding.py
[component-tests]: ../../tests/python/robo_orchard_sim_ut/task_components/
[instruction-tests]: ../../tests/python/robo_orchard_sim_ut/test_instruction_wrapper.py
[render-tests]: ../../tests/python/test_render_instructions_cli.py
[metric-tests]: ../../tests/python/test_scene_metrics.py
[validator-tests]: ../../tests/python/test_scene_validator.py
[checker-tests]: ../../tests/python/test_validator_metrics_light.py
[cf-tests]: ../../tests/python/test_counterfactual_validator.py
