# Pipeline Module Guide

`robo_orchard_sim/pipeline/` orchestrates manipulation synthesis and policy
evaluation from configured tasks through episode execution, recording, and
results. It provides serial multi-config runners, batch plans, deterministic
evaluation shards, and shared summary models.

## Responsibilities and boundaries

This module owns run/episode lifecycle and aggregation. Registered task recipes
and synthesis plans come from [benchmark][benchmark-guide]; environment
configuration from [orchard_env][orchard-guide]; instructions, executors, and
validators from [task components][components-guide]. The
[asset manager][asset-guide] supplies resolution and library restrictions;
[contracts][contracts-guide] defines policy/command payloads;
[ext][ext-guide] executes, resets, and records the
environment. Change a task rubric, robot adapter, or recorder in its owning
module rather than adding task-specific branches to a general episode loop.

## Architecture and lifecycle

Standalone USD generation is separate from task pipelines. See
`scene_generation.md` and
`robo_orchard_sim/scene_generation/runtime/runner.py` for Registry selection,
the original RoboLab solvers, RoomTableScene, settling and screenshots. It
does not add task-consumption or evaluator/synthesis branches.

There are two execution families with different drivers:

```text
task config + asset library + seeds + optional splits/snapshot
  -> benchmark build -> orchard config -> runtime environment
  -> bind episode roles -> reset/settle -> instruction + validator context
  |-> synthesis: atomic-action plan -> joint commands
  `-> evaluation: canonical policy input -> policy actions
  -> step / validate / record -> episode result -> task/group/shard summary
```

Read [data_synthesis/single_task.py][single] for
`TaskDataSynthesisCfg` / `TaskDataSynthesisRunner`, and
[evaluator/evaluator.py][evaluator] for `EvaluatorCfg` / `Evaluator`.
Both expose externally owned runtime entry points. Context managers
`data_synthesis_runtime()` and `evaluation_runtime()` own an Isaac app around
multiple operations; external-runtime callers remain responsible for its
lifetime and for durable output before shutdown.

[multi_task.py][multi-synthesis] and [multi_evaluator.py][multi-evaluation]
run configurations serially while reusing runtime ownership.
[batch_synthesis.py][batch-synthesis] schedules grouped YAML paths and writes
group artifacts; [batch_evaluation.py][batch-evaluation] reuses that plan for
evaluation. Distributed evaluation adds immutable work identity and resource
scheduling, not a second implementation of task semantics.

## Change routing and reuse

| Intended change | Change here; reuse first |
| --- | --- |
| Run a different task, asset scope, or episode budget | Existing single-run cfg and benchmark YAML; keep config paths separate from registered task names. |
| Change synthesis episode behavior | [TaskDataSynthesisRunner][single] hooks and existing atomic-action loop. |
| Change evaluation policy/role/stop behavior | [Evaluator][evaluator] preparation and step paths, shared canonicalization, and task validator. |
| Run several configs | Existing serial multi-runner and run-entry models, not repeated launcher scripts. |
| Plan grouped synthesis/evaluation | Shared [BatchPlan][batch-synthesis], group config builders, and output writers. |
| Change parallel work identity or GPU allocation | [sharding.py][sharding], [manifest.py][manifest], and [scheduling.py][scheduling]. |
| Change shard worker output or lifecycle | [execution.py][execution] and the existing [evaluation CLI][eval-cli]. |
| Change scores or summary output | [evaluator/base.py][results] and shared episode-weighted summary models. |

## Development workflows

### Extend a single-run path

1. Prefer cfg/recipe changes first. New run options need cfg validation,
   runner consumption, and CLI forwarding together. Keep heavyweight Isaac
   imports behind launch/runtime entry points so result/config modules remain
   importable by planning and aggregation tools.
2. Extend the appropriate runner seam: construction, role selection,
   reset/settling, instruction/validator preparation, action/policy step, or
   result/record metadata. Preserve the same episode role registry across
   reset, instruction, execution, and scoring rather than selecting again.
3. Keep commands on the canonical translation path. Synthesis overlays
   translated partial joint commands through `EnvActionState`; evaluation
   canonicalizes observations and translates `UnifiedJointCommand` when
   returned by a policy. Robot-specific logic belongs in schemas/adapters.
4. Validate exceptions and cleanup as well as success. A changed failure path
   must still close the episode environment, finalize its recording, and retain
   its seed/config/error in the appropriate result model.

### Extend batches or distributed execution

1. Reuse group builders for per-config output roots and seed allocation.
   Serial multi-runners have explicit continue-on-task-error behavior and
   typed task results; preserve these instead of silently omitting failures.
2. Change scheduling and execution together if work granularity changes.
   `EvaluationShard` carries config identity, episode offset/count, seeds,
   and fallback candidates. Scene boundaries constrain sharding when several
   target-swap episodes share a scene.
3. Preserve manifest serialization and `validate_shard_result()` checks for
   completed episode order, attempted scenes, skips, and seed schedule. Forward
   new options through manifests/task settings, worker cfgs, CLI orchestration,
   and summaries as applicable. Resource allocation is a deterministic workload
   heuristic, not a guarantee of optimal GPU balance.
4. Write worker result and summary artifacts through `write_json_atomic()`
   inside the live runtime context. Isaac shutdown can force-exit a process;
   do not defer the only durable result write until after closing the app.

### Extend summaries or metadata

Add episode-level evidence at its producer, then update the shared result and
serialization/aggregation consumers. Use `SummaryMetrics.from_results()` and
existing task/shard summaries rather than averaging precomputed rates. Maintain
error/partial status and skip history alongside completed metrics. A new stage
score or checker field must not accidentally change the success denominator.

## Contracts and invariants

- Seeds and scope: synthesis constructs a fresh seeded task per episode;
  evaluation can reuse a scene under `SwapConfig`. Scene asset sampling,
  reset placement, target choice, and wording are separate inputs. In swap
  scenes the reset seed is retained while role/wording selection can vary.
  Synthesis `swap_enabled` does not itself implement multi-episode scene reuse.
- Skips versus failures: designated asset-resolution failures are recorded as
  skipped scenes. Other scene/episode errors produce failed episode results;
  do not turn every exception into a skip. Resampling and explicit fixed scene
  schedules have different quotas; preserve attempted/skipped seed order.
- Scoring: ordinary validators may finish early on success. Fixed-horizon
  validators keep observing until `max_steps`, then call `finalize()` to
  obtain the final score. In single-round evaluation, an explicit output
  with `failed=True` instead ends the episode on that step and preserves
  the failed output without calling `finalize()`. Single-task synthesis
  rejects fixed-horizon validators. Action-plan completion is not itself
  task success; retain validator outcomes separately from stop reasons.
- Counts: `EvaluationResult.episode_num` is the requested budget, while
  `episode_results` records executed/completed outcomes. Current evaluation
  rates and summaries use those outcomes; skipped scenes are tracked
  separately. `success_tasks` in serial multi-results counts runs without a
  task-level error, not tasks whose policy succeeded on every episode.
- Aggregation: combine episode outcomes, not unweighted shard rates.
  Missing/failed shard work remains visible through partial/error status;
  preserve unique work identity and validate results before merging them.
- Recording: `enable_recording` and `num_record` control capture, not how many
  episodes execute. Evaluation uses manual recording; synthesis uses its
  settling-aware controller. Final metadata and async flush must complete
  before consuming output paths or closing the runtime.
- Evaluation step data: `/step_data` replaces `/instruction` and records
  `instruction` plus numeric `task_progress` on each recorded step, sourced
  from `step/data`. Evaluation records after validating the post-action
  state, using the instruction that produced the action and the original
  step timestamp. The terminal frame bypasses subsampling and uses the same
  finalized progress as `/meta_data`. If it cannot be queued within the
  recorder timeout, the episode reports `recording_error` in its metrics
  without changing its score. Queue/composite progress
  averages finalized previous rounds and current-round progress over all
  configured rounds, including untouched future rounds as zero. Successful
  rounds count as one, partial failures retain their progress, and draining
  pending actions does not double-count a completed round.
- Ownership: externally supplied runtime apps are caller-owned. Per-episode
  environment teardown and reusable action/planner state have distinct
  lifetimes; avoid launching a new app per episode or retaining live stage
  references after teardown.

## On-demand paths

- [Distributed manifest][manifest] records the work schedule;
  [scheduling][scheduling] allocates GPU slots and shard counts;
  [execution][execution] owns one worker's policy/runtime/output lifecycle.
- [Batch synthesis][batch-synthesis] writes group results and successful-record
  paths; use those artifacts for downstream selection rather than assuming
  every MCAP is a successful demonstration.
- The evaluation CLI also owns process orchestration and user-facing options.
  Inspect it when changing end-to-end execution, but keep reusable data models
  and algorithms in the pipeline modules.

## Validation and further reading

Use [synthesis tests][synthesis-tests] for run/config/batch behavior and
[evaluation tests][evaluation-tests] for lifecycle, selection, outputs, and
summary semantics. [Distributed tests][distributed-tests] cover deterministic
partitioning and workload allocation; [import tests][import-tests] protect lazy
runtime initialization.

```bash
pytest -c tests/pytest.ini \
  tests/python/pipeline/data_synthesis/test_batch_synthesis.py \
  tests/python/pipeline/evaluator/test_summary.py \
  tests/python/pipeline/evaluator/distributed/test_sharding.py
```

These selected tests are outside the Isaac fixture subtree; follow root
`AGENTS.md` for runtime checks and prerequisites. Reuse
[data_synthesis_example.py][synthesis-cli] and the evaluation CLI for a small
real run after execution changes. Check deterministic identities, instructions,
failure handling, records, and result counts together. Mock runners do not
validate GPU process isolation, physical execution, or recording finalization.

[benchmark-guide]: benchmark.md
[orchard-guide]: orchard_env.md
[components-guide]: task_components.md
[asset-guide]: asset_manager.md
[contracts-guide]: contracts.md
[ext-guide]: ext.md
[single]: ../../robo_orchard_sim/pipeline/data_synthesis/single_task.py
[evaluator]: ../../robo_orchard_sim/pipeline/evaluator/evaluator.py
[multi-synthesis]: ../../robo_orchard_sim/pipeline/data_synthesis/multi_task.py
[multi-evaluation]: ../../robo_orchard_sim/pipeline/evaluator/multi_evaluator.py
[batch-synthesis]: ../../robo_orchard_sim/pipeline/data_synthesis/batch_synthesis.py
[batch-evaluation]: ../../robo_orchard_sim/pipeline/evaluator/batch_evaluation.py
[sharding]: ../../robo_orchard_sim/pipeline/evaluator/distributed/sharding.py
[manifest]: ../../robo_orchard_sim/pipeline/evaluator/distributed/manifest.py
[scheduling]: ../../robo_orchard_sim/pipeline/evaluator/distributed/scheduling.py
[execution]: ../../robo_orchard_sim/pipeline/evaluator/execution.py
[results]: ../../robo_orchard_sim/pipeline/evaluator/base.py
[eval-cli]: ../../examples/manipulation-app/scripts/eval_policy.py
[synthesis-tests]: ../../tests/python/pipeline/data_synthesis/
[evaluation-tests]: ../../tests/python/pipeline/evaluator/
[distributed-tests]: ../../tests/python/pipeline/evaluator/distributed/
[import-tests]: ../../tests/python/pipeline/evaluator/test_evaluator_imports.py
[synthesis-cli]: ../../examples/manipulation-app/scripts/data_synthesis_example.py
