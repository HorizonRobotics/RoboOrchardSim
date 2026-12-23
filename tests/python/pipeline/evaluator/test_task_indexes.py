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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def eval_cli():
    root = Path(__file__).resolve().parents[4]
    script = root / "examples/manipulation-app/scripts/eval_policy.py"
    spec = importlib.util.spec_from_file_location("indexed_eval_cli", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


@pytest.fixture
def indexed_eval_case(tmp_path):
    source = tmp_path / "fruits_plate_oven_kettle.usda"
    source.touch()
    configs = []
    for count in (2, 3):
        task_path = tmp_path / f"task_{count}.yaml"
        nodes = [
            {
                "id": f"step_{index}",
                "task_type": "place_a2b",
                "instruction": "Put the apple in the plate.",
                "role_bindings": {
                    "pick": {"scene_name": "objects/apple"},
                    "place": {"scene_name": "objects/plate"},
                },
            }
            for index in range(count)
        ]
        task_path.write_text(
            yaml.safe_dump(
                {
                    "scene": {
                        "type": "generated_usd",
                        "params": {"usd_path": source.name},
                    },
                    "task": {
                        "params": {
                            "full_instruction": "Put the apple in the plate.",
                            "subtask_queue": nodes,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        configs.append(
            {
                "yaml": task_path.name,
                "max_steps": count * 100,
                "subtask_max_steps": [50] * count,
            }
        )
    index_path = tmp_path / "task_index.yaml"
    index_path.write_text(
        yaml.safe_dump(
            {
                "task_type": "composite",
                "configs": configs,
            }
        ),
        encoding="utf-8",
    )
    return tmp_path, index_path


def write_eval(directory, indexes, *, tasks=None, defaults=None, first=False):
    sources = {}
    if tasks is not None:
        sources["tasks"] = tasks
    if indexes is not None:
        sources["task_indexes"] = indexes
    if first:
        sources = dict(reversed(list(sources.items())))
    path = directory / "evaluation.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "policy": {"model_type": "dummy"},
                "defaults": {"asset_root": "/assets", **(defaults or {})},
                **sources,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def ordinary_indexes(tmp_path):
    indexes = []
    for task_type, entries in (
        ("place_a2b", [("first_z.yaml", 200), ("second_a.yaml", 300)]),
        ("sorting", [("third.yaml", 400)]),
    ):
        configs = []
        for filename, budget in entries:
            (tmp_path / filename).write_text("{}\n", encoding="utf-8")
            configs.append({"yaml": filename, "max_steps": budget})
        index_path = tmp_path / f"{task_type}.index.yaml"
        index_path.write_text(
            yaml.safe_dump({"task_type": task_type, "configs": configs}),
            encoding="utf-8",
        )
        indexes.append(index_path.name)
    return indexes


@pytest.mark.parametrize(("episodes", "seed_override"), [(1, None), (3, 42)])
def test_prepare_evaluation_shards_ordinary_configs_allocate_seeds_in_order(
    tmp_path, eval_cli, ordinary_indexes, episodes, seed_override
):
    path = write_eval(
        tmp_path,
        [{"task_name": "interpretation", "yaml": ordinary_indexes}],
        defaults={"episode_num": episodes, "seed": 100000},
    )
    config = eval_cli.load_eval_config(path, seed_override=seed_override)
    shards = eval_cli.prepare_evaluation_shards(config, gpu_count=1)
    base = 100000 if seed_override is None else seed_override

    assert [
        (
            Path(shard.config_path).name,
            shard.task_type,
            shard.group_id,
            shard.config_index,
            shard.seed_start,
            eval_cli.worker_task_settings(config, shard)["max_steps"],
        )
        for shard in shards["interpretation"]
    ] == [
        ("first_z.yaml", "place_a2b", "group_0000", 0, base, 200),
        ("second_a.yaml", "place_a2b", "group_0001", 0, base + episodes, 300),
        ("third.yaml", "sorting", "group_0002", 0, base + 2 * episodes, 400),
    ]


def test_prepare_evaluation_shards_different_task_names_restart_seed_schedule(
    tmp_path, eval_cli, ordinary_indexes
):
    path = write_eval(
        tmp_path,
        [
            {"task_name": "first_eval", "yaml": ordinary_indexes},
            {"task_name": "second_eval", "yaml": ordinary_indexes[:1]},
        ],
        defaults={"episode_num": 1, "seed": 80},
    )
    config = eval_cli.load_eval_config(path)
    by_task = eval_cli.prepare_evaluation_shards(config, gpu_count=1)

    assert {
        name: [shard.seed_start for shard in shards]
        for name, shards in by_task.items()
    } == {"first_eval": [80, 81, 82], "second_eval": [80, 81]}


def test_load_eval_config_mixed_composite_and_ordinary_indexes_rejects_group(
    indexed_eval_case, eval_cli, ordinary_indexes
):
    directory, index_path = indexed_eval_case
    path = write_eval(
        directory,
        [{"task_name": "mixed", "yaml": [index_path.name, *ordinary_indexes]}],
    )

    with pytest.raises(ValueError, match="cannot mix composite and ordinary"):
        eval_cli.load_eval_config(path)


@pytest.mark.parametrize(
    ("seed_defaults", "expected"),
    [
        pytest.param(
            {"seed": 100000},
            (100000, 100001, 100002, 100003, 100004, 100005),
            id="numeric-yaml-seed",
        ),
        pytest.param({"seeds_file": "seeds.json"}, (99, 12), id="seed-file"),
    ],
)
def test_prepare_evaluation_shards_direct_tasks_keep_independent_schedules(
    tmp_path, eval_cli, seed_defaults, expected
):
    if "seeds_file" in seed_defaults:
        seeds_file = tmp_path / seed_defaults["seeds_file"]
        seeds_file.write_text("[99, 12, 27]", encoding="utf-8")
    task_yaml = tmp_path / "pick.yaml"
    task_yaml.write_text("{}\n", encoding="utf-8")
    task = {"task_type": "pick_category", "yaml": str(task_yaml)}
    path = write_eval(
        tmp_path,
        None,
        tasks={"first_eval": task, "second_eval": task},
        defaults={"episode_num": 2, **seed_defaults},
    )
    config = eval_cli.load_eval_config(path)
    by_task = eval_cli.prepare_evaluation_shards(config, gpu_count=1)

    assert {
        name: tuple(
            seed for shard in shards for seed in shard.candidate_scene_seeds()
        )
        for name, shards in by_task.items()
    } == {"first_eval": expected, "second_eval": expected}


@pytest.mark.parametrize("indexes_first", [False, True])
def test_load_eval_config_mixed_sources_preserves_yaml_order(
    indexed_eval_case, eval_cli, indexes_first
):
    directory, index_path = indexed_eval_case
    path = write_eval(
        directory,
        [{"task_name": "fruits_plate_oven_kettle", "yaml": index_path.name}],
        tasks={"legacy": {"task_type": "pick_category"}},
        first=indexes_first,
    )
    expected = ["legacy", "fruits_plate_oven_kettle"]
    assert [task.name for task in eval_cli.load_eval_config(path).tasks] == (
        list(reversed(expected)) if indexes_first else expected
    )


@pytest.mark.parametrize("seed_override", [None, 42])
def test_load_eval_config_index_only_preserves_independent_config_settings(
    indexed_eval_case, eval_cli, seed_override
):
    directory, index_path = indexed_eval_case
    path = write_eval(
        directory,
        [{"task_name": "fruits_plate_oven_kettle", "yaml": index_path.name}],
        defaults={"max_steps": 1000, "seed": 10, "shards": 2},
    )
    result = eval_cli.load_eval_config(path, seed_override=seed_override)
    assert [
        (
            cfg.num_rounds,
            cfg.max_steps,
            cfg.subtask_max_steps,
            cfg.seed,
            cfg.shards,
        )
        for cfg in result.configurations("fruits_plate_oven_kettle")
    ] == [
        (2, 200, [50, 50], 10 if seed_override is None else 42, 2),
        (3, 300, [50, 50, 50], 10 if seed_override is None else 42, 2),
    ]


@pytest.mark.parametrize("legacy_conflict", [False, True])
def test_load_eval_config_duplicate_scene_name_raises_value_error(
    indexed_eval_case, eval_cli, legacy_conflict
):
    directory, index_path = indexed_eval_case
    tasks = (
        {"fruits_plate_oven_kettle": {"task_type": "pick_category"}}
        if legacy_conflict
        else None
    )
    indexes = [
        {"task_name": "fruits_plate_oven_kettle", "yaml": index_path.name}
    ] * (1 if legacy_conflict else 2)
    path = write_eval(directory, indexes, tasks=tasks)
    with pytest.raises(ValueError, match="duplicate task_name"):
        eval_cli.load_eval_config(path)


def test_load_eval_config_multiple_indexes_combines_configs_in_order(
    indexed_eval_case, eval_cli
):
    directory, index_path = indexed_eval_case
    second_scene = directory / "second_scene"
    second_scene.mkdir()
    for source in directory.iterdir():
        if source.is_file():
            (second_scene / source.name).write_bytes(source.read_bytes())
    path = write_eval(
        directory,
        [
            {
                "task_name": "multi_scene",
                "yaml": [
                    f"{second_scene.name}/{index_path.name}",
                    index_path.name,
                ],
                "instruction_mode": "full",
            }
        ],
    )

    result = eval_cli.load_eval_config(path)
    assert [
        (cfg.yaml, cfg.max_steps, cfg.instruction_mode)
        for cfg in result.configurations("multi_scene")
    ] == [
        (str(scene / f"task_{count}.yaml"), count * 100, "full")
        for scene in (second_scene, directory)
        for count in (2, 3)
    ]


def test_load_eval_config_indexes_with_shared_config_rejects_duplicate(
    indexed_eval_case, eval_cli
):
    directory, index_path = indexed_eval_case
    second_index = directory / "second_index.yaml"
    second_index.write_bytes(index_path.read_bytes())
    path = write_eval(
        directory,
        [
            {
                "task_name": "multi_scene",
                "yaml": [index_path.name, second_index.name],
            }
        ],
    )

    with pytest.raises(ValueError, match="duplicate config path"):
        eval_cli.load_eval_config(path)


@pytest.mark.parametrize(
    ("indexes", "message"),
    [
        ([], "task_indexes must be a nonempty YAML list"),
        ("task_index.yaml", "task_indexes must be a nonempty YAML list"),
        (
            [{"task_name": "scene_eval", "yaml": "*.yaml"}],
            "task_indexes requires explicit YAML paths",
        ),
        (
            [{"task_name": "scene_eval", "yaml": []}],
            "task_indexes requires explicit YAML paths",
        ),
        (
            [{"task_name": "scene_eval", "yaml": ["task_index.yaml", 42]}],
            "task_indexes requires explicit YAML paths",
        ),
    ],
)
def test_load_eval_config_invalid_index_list_raises_value_error(
    indexed_eval_case, eval_cli, indexes, message
):
    directory, index_path = indexed_eval_case
    path = write_eval(directory, indexes, tasks={})
    with pytest.raises(ValueError, match=message):
        eval_cli.load_eval_config(path)


def test_load_eval_config_empty_tasks_with_index_returns_scene(
    indexed_eval_case, eval_cli
):
    directory, index_path = indexed_eval_case
    path = write_eval(
        directory,
        [{"task_name": "fruits_plate_oven_kettle", "yaml": index_path.name}],
        tasks={},
    )
    assert [task.name for task in eval_cli.load_eval_config(path).tasks] == [
        "fruits_plate_oven_kettle"
    ]


@pytest.mark.parametrize("sources", [{}, {"tasks": {}}, {"task_indexes": []}])
def test_load_eval_config_empty_sources_raises_value_error(
    indexed_eval_case, eval_cli, sources
):
    directory, index_path = indexed_eval_case
    path = write_eval(
        directory, sources.get("task_indexes"), tasks=sources.get("tasks")
    )
    with pytest.raises(ValueError, match="no tasks|nonempty YAML list"):
        eval_cli.load_eval_config(path)


@pytest.mark.parametrize("reverse", [False, True])
def test_load_eval_config_multiple_scene_indexes_preserves_list_order(
    indexed_eval_case, eval_cli, reverse
):
    directory, first_index = indexed_eval_case
    source = directory / "drawer_scene.usda"
    source.touch()
    payload = yaml.safe_load((directory / "task_2.yaml").read_text())
    payload["scene"]["params"]["usd_path"] = source.name
    second_task = directory / "drawer_task.yaml"
    second_task.write_text(yaml.safe_dump(payload), encoding="utf-8")
    second_index = directory / "drawer_index.yaml"
    second_index.write_text(
        yaml.safe_dump(
            {
                "task_type": "composite",
                "configs": [{"yaml": second_task.name}],
            }
        ),
        encoding="utf-8",
    )
    indexes = [
        {"task_name": "fruits_plate_oven_kettle", "yaml": first_index.name},
        {"task_name": "drawer_scene", "yaml": second_index.name},
    ]
    expected = ["fruits_plate_oven_kettle", "drawer_scene"]
    if reverse:
        indexes.reverse()
        expected.reverse()
    path = write_eval(directory, indexes)
    assert [task.name for task in eval_cli.load_eval_config(path).tasks] == (
        expected
    )


def test_load_eval_config_cli_seed_discards_unset_default_paths(
    indexed_eval_case, eval_cli, monkeypatch
):
    monkeypatch.delenv("TASK_INDEX_UNSET", raising=False)
    directory, index_path = indexed_eval_case
    path = write_eval(
        directory,
        [{"task_name": "fruits_plate_oven_kettle", "yaml": index_path.name}],
        defaults={
            "seed": "${TASK_INDEX_UNSET}",
            "seeds_file": "${TASK_INDEX_UNSET}/seeds.json",
        },
    )
    result = eval_cli.load_eval_config(path, seed_override=42)
    assert [
        (config.seed, config.seeds_file)
        for config in result.configurations("fruits_plate_oven_kettle")
    ] == [(42, None), (42, None)]


def test_prepare_evaluation_shards_scene_configs_keep_distinct_worker_budgets(
    indexed_eval_case, eval_cli
):
    directory, index_path = indexed_eval_case
    path = write_eval(
        directory,
        [{"task_name": "fruits_plate_oven_kettle", "yaml": index_path.name}],
        defaults={"episode_num": 1},
    )
    config = eval_cli.load_eval_config(path)
    shards = eval_cli.prepare_evaluation_shards(config, gpu_count=1)
    assert [
        (
            shard.config_index,
            Path(shard.config_path).name,
            eval_cli.worker_task_settings(config, shard)["num_rounds"],
            eval_cli.worker_task_settings(config, shard)["max_steps"],
            eval_cli.worker_task_settings(config, shard)["subtask_max_steps"],
        )
        for shard in shards["fruits_plate_oven_kettle"]
    ] == [
        (0, "task_2.yaml", 2, 200, [50, 50]),
        (1, "task_3.yaml", 3, 300, [50, 50, 50]),
    ]


def test_load_eval_config_cli_seed_file_discards_unset_default_seed(
    indexed_eval_case, eval_cli, monkeypatch
):
    monkeypatch.delenv("TASK_INDEX_UNSET", raising=False)
    directory, index_path = indexed_eval_case
    payload = yaml.safe_load(index_path.read_text(encoding="utf-8"))
    payload["configs"] = payload["configs"][:1]
    index_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    seeds_file = directory / "seeds.json"
    seeds_file.write_text("[42]", encoding="utf-8")
    path = write_eval(
        directory,
        [{"task_name": "fruits_plate_oven_kettle", "yaml": index_path.name}],
        defaults={
            "episode_num": 1,
            "seed": "${TASK_INDEX_UNSET}/default-seeds.json",
            "seeds_file": "${TASK_INDEX_UNSET}/seeds.json",
        },
    )
    result = eval_cli.load_eval_config(path, seed_override=seeds_file)
    config = result.configurations("fruits_plate_oven_kettle")[0]
    assert config.scene_seeds == (42,)


def test_worker_task_settings_unknown_config_index_raises_value_error(
    indexed_eval_case, eval_cli
):
    directory, index_path = indexed_eval_case
    config = eval_cli.load_eval_config(
        write_eval(
            directory,
            [
                {
                    "task_name": "fruits_plate_oven_kettle",
                    "yaml": index_path.name,
                }
            ],
        )
    )
    shard = eval_cli.prepare_evaluation_shards(config, gpu_count=1)[
        "fruits_plate_oven_kettle"
    ][0]
    with pytest.raises(ValueError, match="config identity"):
        eval_cli.worker_task_settings(config, replace(shard, config_index=99))


@pytest.mark.parametrize("mode", [None, "full", "subtask"])
def test_load_eval_config_index_mode_propagates_to_every_worker(
    indexed_eval_case, eval_cli, mode
):
    directory, index_path = indexed_eval_case
    reference = {
        "task_name": "fruits_plate_oven_kettle",
        "yaml": index_path.name,
    }
    if mode is not None:
        reference["instruction_mode"] = mode
    path = write_eval(directory, [reference], defaults={"episode_num": 1})
    config = eval_cli.load_eval_config(path)
    shards = eval_cli.prepare_evaluation_shards(config, gpu_count=1)
    assert [
        eval_cli.worker_task_settings(config, shard)["instruction_mode"]
        for shard in shards["fruits_plate_oven_kettle"]
    ] == [mode or "full", mode or "full"]


def test_composite_example_public_config_keeps_native_camera_mode(
    indexed_eval_case, eval_cli, monkeypatch
):
    directory, index_path = indexed_eval_case
    root = Path(__file__).resolve().parents[4]
    example = root / "examples/manipulation-app/configs/composite.yaml"
    template = yaml.safe_load(example.read_text())
    for entry in template["task_indexes"]:
        entry["yaml"] = index_path.name
    monkeypatch.setenv("ORCHARD_ASSET", str(directory))
    path = directory / "evaluation.yaml"
    path.write_text(yaml.safe_dump(template))

    config = eval_cli.load_eval_config(path)
    assert {
        task.camera_mode
        for group in config.tasks
        for task in config.configurations(group.name)
    } == {"native"}


def test_load_eval_config_index_camera_mode_overrides_default(
    indexed_eval_case, eval_cli
):
    directory, index_path = indexed_eval_case
    path = write_eval(
        directory,
        [
            {
                "task_name": "rgb_eval",
                "yaml": index_path.name,
                "camera_mode": "rgb_only",
            }
        ],
        defaults={"camera_mode": "native"},
    )
    config = eval_cli.load_eval_config(path)
    shards = eval_cli.prepare_evaluation_shards(config, gpu_count=1)[
        "rgb_eval"
    ]
    assert [
        (
            shard.camera_mode,
            eval_cli.worker_task_settings(config, shard)["camera_mode"],
        )
        for shard in shards
    ] == [("rgb_only", "rgb_only")] * 2


@pytest.mark.parametrize("mode", [None, "full", "subtask"])
def test_load_eval_config_direct_task_mode_returns_resolved_value(
    indexed_eval_case, eval_cli, mode
):
    directory, _ = indexed_eval_case
    task = {"task_type": "composite", "yaml": "task_2.yaml"}
    if mode is not None:
        task["instruction_mode"] = mode
    path = write_eval(directory, None, tasks={"direct": task})
    assert eval_cli.load_eval_config(path).task("direct").instruction_mode == (
        mode or "full"
    )


@pytest.mark.parametrize("location", ["task", "index"])
@pytest.mark.parametrize("mode", [None, "round"])
def test_load_eval_config_invalid_instruction_mode_raises_value_error(
    indexed_eval_case, eval_cli, location, mode
):
    directory, index_path = indexed_eval_case
    if location == "index":
        path = write_eval(
            directory,
            [
                {
                    "task_name": "scene_eval",
                    "yaml": index_path.name,
                    "instruction_mode": mode,
                }
            ],
        )
    else:
        path = write_eval(
            directory,
            None,
            tasks={
                "direct": {
                    "task_type": "composite",
                    "yaml": "task_2.yaml",
                    "instruction_mode": mode,
                }
            },
        )
    with pytest.raises(ValueError, match="instruction_mode"):
        eval_cli.load_eval_config(path)


@pytest.mark.parametrize("location", ["defaults", "ordinary_task"])
def test_load_eval_config_inapplicable_instruction_mode_raises_value_error(
    indexed_eval_case, eval_cli, location
):
    directory, _ = indexed_eval_case
    task = {"task_type": "pick_category"}
    defaults = {}
    if location == "defaults":
        defaults["instruction_mode"] = "full"
    else:
        task["instruction_mode"] = "full"
    path = write_eval(
        directory, None, tasks={"ordinary": task}, defaults=defaults
    )
    with pytest.raises(ValueError, match="instruction_mode"):
        eval_cli.load_eval_config(path)


def test_load_eval_config_legacy_index_reference_raises_value_error(
    indexed_eval_case, eval_cli
):
    directory, index_path = indexed_eval_case
    path = write_eval(directory, [index_path.name])
    with pytest.raises(ValueError, match="mapping"):
        eval_cli.load_eval_config(path)


@pytest.mark.parametrize(
    "reference",
    [
        {},
        {"yaml": None},
        {"yaml": "task_index.yaml", "unsupported": True},
    ],
)
def test_load_eval_config_invalid_index_reference_raises_value_error(
    indexed_eval_case, eval_cli, reference
):
    directory, _ = indexed_eval_case
    path = write_eval(directory, [{"task_name": "scene_eval", **reference}])
    with pytest.raises(ValueError, match="task_indexes"):
        eval_cli.load_eval_config(path)


@pytest.mark.parametrize(
    "name_fields",
    [{}, {"task_name": ""}, {"task_name": 7}, {"task_name": "../bad"}],
)
def test_load_eval_config_invalid_index_name_rejects_before_file_loading(
    tmp_path, eval_cli, name_fields
):
    path = write_eval(
        tmp_path, [{"yaml": "missing_index.yaml", **name_fields}]
    )
    with pytest.raises(ValueError, match=r"task_indexes\[0\]\.task_name"):
        eval_cli.load_eval_config(path)


def write_repeated_eval(directory, index_path, *, defaults=None):
    return write_eval(
        directory,
        [
            {
                "task_name": "first_eval",
                "yaml": index_path.name,
                "instruction_mode": "full",
            },
            {
                "task_name": "second_eval",
                "yaml": index_path.name,
                "instruction_mode": "subtask",
            },
        ],
        defaults=defaults,
    )


def test_load_eval_config_repeated_index_resolves_named_instances(
    indexed_eval_case, eval_cli
):
    directory, index_path = indexed_eval_case
    path = write_repeated_eval(directory, index_path)
    config = eval_cli.load_eval_config(path)
    assert [
        (
            task.name,
            [(entry.name, entry.instruction_mode) for entry in task.configs],
        )
        for task in config.tasks
    ] == [
        ("first_eval", [("first_eval", "full")] * 2),
        ("second_eval", [("second_eval", "subtask")] * 2),
    ]


def test_prepare_evaluation_shards_repeated_index_keeps_identical_schedules(
    indexed_eval_case, eval_cli
):
    directory, index_path = indexed_eval_case
    config = eval_cli.load_eval_config(
        write_repeated_eval(
            directory, index_path, defaults={"episode_num": 2, "seed": 10}
        )
    )
    by_task = eval_cli.prepare_evaluation_shards(config, gpu_count=2)
    schedules = {
        name: [
            (
                shard.config_path,
                shard.config_index,
                shard.seed_start,
                shard.episode_offset,
                shard.episode_count,
            )
            for shard in shards
        ]
        for name, shards in by_task.items()
    }
    assert schedules["first_eval"] == schedules["second_eval"]


def test_run_shard_repeated_index_persists_independent_mode_outputs(
    tmp_path, monkeypatch, eval_cli
):
    from test_evaluator import (
        TestEvaluator as RuntimeHarness,
        _QueueSingleStepPolicy as QueueSingleStepPolicy,
    )

    from robo_orchard_sim.pipeline.evaluator.distributed import (
        EvaluationManifest,
    )
    from robo_orchard_sim.pipeline.evaluator.execution import run_shard
    from robo_orchard_sim.policy import factory

    source = tmp_path / "scene.usda"
    source.touch()

    def build_runtime_task():
        _, task_yaml = RuntimeHarness().build_composite_runtime(
            monkeypatch,
            tmp_path,
            outcomes=[(True, 1.0), (True, 1.0)],
        )
        payload = yaml.safe_load(task_yaml.read_text())
        payload["scene"] = {
            "type": "generated_usd",
            "params": {"usd_path": str(source)},
        }
        task_yaml.write_text(yaml.safe_dump(payload), encoding="utf-8")
        return task_yaml

    task_yaml = build_runtime_task()
    index_path = tmp_path / "task_index.yaml"
    index_path.write_text(
        yaml.safe_dump(
            {
                "task_type": "composite",
                "configs": [{"yaml": task_yaml.name}],
            }
        ),
        encoding="utf-8",
    )
    config = eval_cli.load_eval_config(
        write_repeated_eval(
            tmp_path, index_path, defaults={"episode_num": 1, "max_steps": 8}
        )
    )
    by_task = eval_cli.prepare_evaluation_shards(config, gpu_count=1)
    outcomes = {}
    for name, shards in by_task.items():
        build_runtime_task()
        monkeypatch.setattr(
            factory,
            "create_policy_from_model_cfg",
            lambda config: QueueSingleStepPolicy(),
        )
        shard = shards[0]
        exit_code = run_shard(
            manifest=EvaluationManifest(name, "dummy", tuple(shards)),
            shard=shard,
            task_settings=eval_cli.worker_task_settings(config, shard),
            policy_config={},
            output_dir=tmp_path / "output",
            enable_recording=False,
        )
        output = tmp_path / "output" / name / "shards" / shard.shard_id
        settings = yaml.safe_load(
            (output / "config" / "evaluation_settings.yaml").read_text()
        )
        outcomes[name] = (
            exit_code,
            settings["task_name"],
            settings["instruction_mode"],
            (output / "eval_result.json").is_file(),
        )
    assert outcomes == {
        "first_eval": (0, "composite", "full", True),
        "second_eval": (0, "composite", "subtask", True),
    }
