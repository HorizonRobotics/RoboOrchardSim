# Project RoboOrchard
#
# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

import json
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from robo_orchard_sim import benchmark
from robo_orchard_sim.pipeline.data_synthesis.batch_synthesis import (
    BatchGroup,
    BatchPlan,
)
from robo_orchard_sim.pipeline.evaluator.distributed import (
    EvaluationManifest,
    build_evaluation_shards,
    validate_shard_result,
)
from robo_orchard_sim.pipeline.evaluator.execution import run_shard


@pytest.mark.parametrize(
    ("manifest_enabled", "task_enabled"), [(True, False), (False, True)]
)
def test_run_shard_negative_validation_mismatch_raises_value_error(
    tmp_path, manifest_enabled, task_enabled
):
    plan = BatchPlan(
        "batch", "place_a2b", 1, 0, [BatchGroup("group", 0, ["task.yaml"])]
    )
    shard = replace(
        build_evaluation_shards(
            plan=plan, task_name="place", shards_per_config=1
        )[0],
        negative_validation=manifest_enabled,
    )
    with pytest.raises(ValueError, match="negative_validation"):
        run_shard(
            manifest=EvaluationManifest("run", "dummy", (shard,)),
            shard=shard,
            task_settings={"swap": {}, "negative_validation": task_enabled},
            policy_config={},
            output_dir=tmp_path,
            enable_recording=False,
        )


@pytest.mark.parametrize("entrypoint", ["batch", "shard"])
@pytest.mark.parametrize("camera_mode", ["native", "rgb_only"])
@pytest.mark.parametrize("enabled", [False, True])
def test_evaluation_output_configured_modes_saves_resolved_settings(
    tmp_path, monkeypatch, entrypoint, camera_mode, enabled
):
    from test_evaluator import (
        TestEvaluator as RuntimeHarness,
        _QueueSingleStepPolicy as QueueSingleStepPolicy,
    )

    from robo_orchard_sim.pipeline.evaluator.batch_evaluation import (
        build_evaluator_cfgs_for_group,
        copy_task_configs_to_output_dirs,
    )
    from robo_orchard_sim.policy import factory

    mode = "full"
    settings = {"negative_validation": True} if enabled else {}
    _, task_yaml = RuntimeHarness().build_composite_runtime(
        monkeypatch, tmp_path, outcomes=[(True, 1.0), (True, 1.0)]
    )
    plan = BatchPlan(
        batch_id="test",
        task="composite",
        episodes_per_config=1,
        base_seed=0,
        groups=[BatchGroup("group", 0, [str(task_yaml)])],
    )
    if entrypoint == "batch":
        entries = build_evaluator_cfgs_for_group(
            plan=plan,
            group_id="group",
            asset_root="/assets",
            output_root_dir=str(tmp_path),
            max_steps=8,
            instruction_mode=mode,
            camera_mode=camera_mode,
            negative_validation=enabled,
        )
        copy_task_configs_to_output_dirs(
            entries=entries, output_root_dir=str(tmp_path)
        )
        config_dir = tmp_path / "group" / "config_0000" / "config"
    else:
        monkeypatch.setattr(
            factory,
            "create_policy_from_model_cfg",
            lambda config: QueueSingleStepPolicy(),
        )
        shard = replace(
            build_evaluation_shards(
                plan=plan,
                task_name="composite",
                shards_per_config=1,
                episodes_per_scene=1,
            )[0],
            camera_mode=camera_mode,
            negative_validation=enabled,
        )
        run_shard(
            manifest=EvaluationManifest("run", "dummy", (shard,)),
            shard=shard,
            task_settings={
                "asset_root": "/assets",
                "max_steps": 8,
                "instruction_mode": mode,
                "camera_mode": camera_mode,
                "snapshot": None,
                "splits": None,
                "swap": {"enabled": False},
                **settings,
            },
            policy_config={},
            output_dir=tmp_path,
            enable_recording=False,
        )
        config_dir = (
            tmp_path / "composite" / "shards" / shard.shard_id / "config"
        )
    expected_settings = {
        "task_name": "composite",
        "task_config_path": str(task_yaml),
        "instruction_mode": mode,
        **settings,
    }
    if camera_mode != "native":
        expected_settings["camera_mode"] = camera_mode
    assert (
        yaml.safe_load((config_dir / "evaluation_settings.yaml").read_text())
        == expected_settings
    )


@pytest.mark.parametrize("output_format", ["json", "jsonl"])
def test_group_outputs_partial_failure_preserves_queue_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    output_format: str,
) -> None:
    from dataclasses import asdict

    from test_evaluator import (
        TestEvaluator as RuntimeHarness,
        _ProgressQueueTask as ProgressQueueTask,
        _QueueSingleStepPolicy as QueueSingleStepPolicy,
    )

    from robo_orchard_sim.pipeline.evaluator import (
        EvaluationRunEntry,
        EvaluationRuntime,
        EvaluatorCfg,
        MultiEvaluatorCfg,
    )
    from robo_orchard_sim.pipeline.evaluator.batch_evaluation import (
        write_group_outputs,
    )

    RuntimeHarness().build_queue_runtime(
        monkeypatch,
        task_type=ProgressQueueTask,
        outcomes=[(True, 1.0), (False, 0.5), (True, 1.0), (False, 0.0)],
    )
    result_path = tmp_path / "eval_result.json"
    result = MultiEvaluatorCfg(
        entries=[
            EvaluationRunEntry(
                evaluator_cfg=EvaluatorCfg(
                    task_name="place_a2b",
                    asset_root="/assets",
                    num_rounds=4,
                    max_steps=4,
                    subtask_max_steps=[1] * 4,
                ),
                result_json_path=str(result_path),
            )
        ]
    )().evaluate(
        QueueSingleStepPolicy(), runtime=EvaluationRuntime(sim_app=object())
    )
    write_group_outputs(
        output_dir=str(tmp_path),
        plan=BatchPlan(
            batch_id="test",
            task="place_a2b",
            episodes_per_config=1,
            base_seed=0,
            groups=[BatchGroup("group", 0, ["task.yaml"])],
        ),
        group_id="group",
        result=result,
    )

    if output_format == "json":
        saved_episode = json.loads(result_path.read_text())["episode_results"][
            0
        ]
    else:
        saved_episode = json.loads(
            (tmp_path / "all_episode_eval_records_place_a2b.jsonl").read_text()
        )
    episode = asdict(result.task_results[0].result.episode_results[0])
    exported_fields = (
        "seed",
        "success",
        "progress",
        "steps",
        "stop_reason",
        "metrics",
    )
    assert {field: saved_episode[field] for field in exported_fields} == {
        field: episode[field] for field in exported_fields
    }


@pytest.mark.parametrize("subtask_max_steps", [None, [3, 1], [1, 1]])
def test_run_shard_subtask_queue_executes_two_rounds_and_persists_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subtask_max_steps,
) -> None:
    from test_evaluator import (
        TestEvaluator as RuntimeHarness,
        _QueueChunkPolicy as QueueChunkPolicy,
    )

    from robo_orchard_sim.policy import factory

    _, task = RuntimeHarness().build_queue_runtime(monkeypatch)
    timeout_then_success = subtask_max_steps == [1, 1]
    if timeout_then_success:
        task.success_steps = [100, 2]
    monkeypatch.setattr(
        factory,
        "create_policy_from_model_cfg",
        lambda config: QueueChunkPolicy(),
    )
    task_yaml = tmp_path / "task.yaml"
    task_yaml.write_text("{}\n")
    plan = BatchPlan(
        batch_id="test",
        task="place_a2b",
        episodes_per_config=1,
        base_seed=100,
        groups=[BatchGroup("group", 100, [str(task_yaml)])],
    )
    shard = build_evaluation_shards(
        plan=plan,
        task_name="place",
        shards_per_config=1,
        episodes_per_scene=1,
    )[0]
    manifest = EvaluationManifest("run", "dummy", (shard,))

    exit_code = run_shard(
        manifest=manifest,
        shard=shard,
        task_settings={
            "asset_root": str(tmp_path),
            "max_steps": 6,
            "num_rounds": 2,
            "subtask_max_steps": subtask_max_steps,
            "snapshot": None,
            "splits": None,
            "swap": {"enabled": False},
        },
        policy_config={"policy": "dummy"},
        output_dir=tmp_path,
        enable_recording=False,
    )

    result_path = (
        tmp_path / "place" / "shards" / shard.shard_id / "eval_result.json"
    )
    payload = json.loads(result_path.read_text())
    validate_shard_result(shard, payload)
    episode = payload["episode_results"][0]
    assert (
        exit_code,
        episode["success"],
        episode["steps"],
        episode["stop_reason"],
        episode["metrics"]["task_progress_ordered"],
    ) == (
        0,
        not timeout_then_success,
        2 if timeout_then_success else 4,
        "subtasks_completed" if timeout_then_success else "success",
        0.0 if timeout_then_success else 1.0,
    )
    if subtask_max_steps is not None:
        assert [
            record["max_step"] for record in episode["metrics"]["subtasks"]
        ] == subtask_max_steps
    assert [
        (
            record["targets"]["pick"]["scene_name"],
            record["targets"]["place"]["scene_name"],
            record["success"],
            record["start_step"],
            record["end_step"],
        )
        for record in episode["metrics"]["subtasks"]
    ] == [
        (
            "actor_a",
            "actor_b",
            not timeout_then_success,
            1,
            1 if timeout_then_success else 3,
        ),
        (
            "actor_b",
            "actor_a",
            True,
            2 if timeout_then_success else 4,
            2 if timeout_then_success else 4,
        ),
    ]


@pytest.mark.parametrize(
    ("task_options", "message"),
    [
        ({"support_queue": False}, "_QueueTask"),
        ({"fixed_horizon": True}, "fixed_horizon"),
    ],
)
def test_run_shard_unsupported_subtask_queue_persists_task_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task_options,
    message,
) -> None:
    from test_evaluator import (
        TestEvaluator as RuntimeHarness,
        _QueueSingleStepPolicy as QueueSingleStepPolicy,
    )

    from robo_orchard_sim.policy import factory

    RuntimeHarness().build_queue_runtime(monkeypatch, **task_options)
    monkeypatch.setattr(
        factory,
        "create_policy_from_model_cfg",
        lambda config: QueueSingleStepPolicy(),
    )
    task_yaml = tmp_path / "task.yaml"
    task_yaml.write_text("{}\n")
    plan = BatchPlan(
        batch_id="test",
        task="place_a2b",
        episodes_per_config=1,
        base_seed=0,
        groups=[BatchGroup("group", 0, [str(task_yaml)])],
    )
    shard = build_evaluation_shards(
        plan=plan, task_name="place", shards_per_config=1
    )[0]
    exit_code = run_shard(
        manifest=EvaluationManifest("run", "dummy", (shard,)),
        shard=shard,
        task_settings={
            "asset_root": str(tmp_path),
            "max_steps": 6,
            "num_rounds": 2,
            "snapshot": None,
            "splits": None,
            "swap": {"enabled": False},
        },
        policy_config={"policy": "dummy"},
        output_dir=tmp_path,
        enable_recording=False,
    )
    shard_dir = tmp_path / "place" / "shards" / shard.shard_id
    summary = json.loads((shard_dir / "shard_summary.json").read_text())

    assert (exit_code, summary["status"], summary["episodes"]) == (
        1,
        "error",
        0,
    )
    assert message in summary["error"]
    assert not (shard_dir / "eval_result.json").exists()


@pytest.mark.parametrize("num_rounds", [1, 3])
def test_run_shard_subtask_queue_keeps_episode_seed_and_shard_schedule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    num_rounds: int,
) -> None:
    from test_evaluator import (
        TestEvaluator as RuntimeHarness,
        _QueueSingleStepPolicy as QueueSingleStepPolicy,
        _StepState as StepState,
        _StubOrchardEnv as StubOrchardEnv,
        _StubStepEnv as StubStepEnv,
        _TimelineQueueTask as TimelineQueueTask,
    )

    from robo_orchard_sim.policy import factory

    task_yaml = tmp_path / "task.yaml"
    task_yaml.write_text("{}\n")
    plan = BatchPlan(
        batch_id="test",
        task="place_a2b",
        episodes_per_config=3,
        base_seed=100,
        groups=[BatchGroup("group", 100, [str(task_yaml)])],
    )
    shards = build_evaluation_shards(
        plan=plan,
        task_name="place",
        shards_per_config=2,
        episodes_per_scene=1,
    )
    shard = shards[0]
    manifest = EvaluationManifest("run", "dummy", tuple(shards))
    orchards = []
    for _ in range(shard.episode_count):
        env = StubStepEnv(episodes=[[StepState() for _ in range(7)]])
        orchard = StubOrchardEnv(env=env, success_steps=[])
        orchard.task = TimelineQueueTask()
        orchards.append(orchard)
    RuntimeHarness().patch_runtime(monkeypatch, tasks=orchards)
    monkeypatch.setattr(
        factory,
        "create_policy_from_model_cfg",
        lambda config: QueueSingleStepPolicy(),
    )

    exit_code = run_shard(
        manifest=manifest,
        shard=shard,
        task_settings={
            "asset_root": str(tmp_path),
            "max_steps": 7,
            "num_rounds": num_rounds,
            "snapshot": None,
            "splits": None,
            "swap": {"enabled": False},
        },
        policy_config={"policy": "dummy"},
        output_dir=tmp_path,
        enable_recording=False,
    )

    payload = json.loads(
        (
            tmp_path / "place" / "shards" / shard.shard_id / "eval_result.json"
        ).read_text()
    )
    validate_shard_result(shard, payload)
    assert (exit_code, len(manifest.shards), payload["episode_num"]) == (
        0,
        2,
        shard.episode_count,
    )
    assert [
        (episode["seed"], episode["success"], episode["steps"])
        for episode in payload["episode_results"]
    ] == [
        (shard.seed_start + index, True, 3 * num_rounds - 2)
        for index in range(shard.episode_count)
    ]


@pytest.mark.parametrize("failure", [RuntimeError, SystemExit])
def test_run_shard_scene_failure_persists_outcome_before_runtime_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: type[BaseException],
) -> None:
    task_yaml = tmp_path / "task.yaml"
    task_yaml.write_text("{}\n")
    plan = BatchPlan(
        batch_id="test",
        task="place_a2b_hard",
        episodes_per_config=2,
        base_seed=100,
        groups=[BatchGroup("group", 100, [str(task_yaml)])],
    )
    shard = build_evaluation_shards(
        plan=plan,
        task_name="place",
        shards_per_config=1,
        episodes_per_scene=2,
    )[0]
    manifest = EvaluationManifest("run", "dummy", (shard,))
    shard_dir = tmp_path / "place" / "shards" / shard.shard_id
    saved_at_shutdown = []

    class Launcher:
        def __init__(self, **kwargs):
            self.app = object()

        def close(self):
            saved_at_shutdown.append(
                json.loads((shard_dir / "shard_summary.json").read_text())
            )

    def build_task(*args, **kwargs):
        raise failure("scene failed")

    launcher_module = types.ModuleType("robo_orchard_sim.launcher")
    monkeypatch.setattr(
        launcher_module, "SimpleIsaacAppLauncher", Launcher, raising=False
    )
    monkeypatch.setitem(sys.modules, launcher_module.__name__, launcher_module)
    monkeypatch.setattr(benchmark, "build_task", build_task)
    result = run_shard(
        manifest=manifest,
        shard=shard,
        task_settings={
            "asset_root": str(tmp_path),
            "max_steps": 1,
            "snapshot": None,
            "splits": None,
            "swap": {"enabled": True, "swap_per_scene": 2},
        },
        policy_config={"policy": "dummy"},
        output_dir=tmp_path,
        enable_recording=False,
    )

    assert (shard_dir / "config" / task_yaml.name).read_text() == "{}\n"
    summary = saved_at_shutdown[0]
    assert (result, summary["configs"][0]["error"]) == (
        (1, "SystemExit: scene failed") if failure is SystemExit else (0, None)
    )
    if failure is RuntimeError:
        payload = json.loads((shard_dir / "eval_result.json").read_text())
        validate_shard_result(shard, payload)
