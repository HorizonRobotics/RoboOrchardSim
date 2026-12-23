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

"""Selector configuration through public YAML and batch interfaces."""

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

from robo_orchard_sim.pipeline.data_synthesis.batch_synthesis import (
    BatchGroup,
    BatchPlan,
)
from robo_orchard_sim.pipeline.evaluator.batch_evaluation import (
    build_evaluator_cfgs_for_group,
)
from robo_orchard_sim.pipeline.evaluator.evaluator import (
    EvaluatorCfg,
    SwapConfig,
)


@pytest.fixture
def two_step_composite_yaml(tmp_path):
    nodes = [
        {
            "id": str(index),
            "task_type": "place_a2b",
            "instruction": "put banana in plate",
            "role_bindings": {
                "pick": {"scene_name": "objects/banana"},
                "place": {"scene_name": "objects/plate"},
            },
        }
        for index in range(2)
    ]
    path = tmp_path / "composite.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "task": {
                    "params": {
                        "full_instruction": "put banana in plate twice",
                        "subtask_queue": nodes,
                    }
                }
            }
        )
    )
    return path


def test_composite_round_count_omitted_uses_queue_length(
    two_step_composite_yaml,
):
    cfg = EvaluatorCfg(
        task_name="composite",
        asset_root="/assets",
        task_config_path=str(two_step_composite_yaml),
        subtask_max_steps=[20, None],
    )
    assert cfg.num_rounds == 2


@pytest.mark.parametrize("count", [1, 3, None, True, 2.0])
def test_composite_round_count_inconsistent_value_raises_value_error(
    two_step_composite_yaml, count
):
    with pytest.raises(ValueError, match="num_rounds"):
        EvaluatorCfg(
            task_name="composite",
            asset_root="/assets",
            task_config_path=str(two_step_composite_yaml),
            num_rounds=count,
        )


def test_composite_round_count_batch_omission_uses_queue_length(
    two_step_composite_yaml, tmp_path
):
    entries = build_evaluator_cfgs_for_group(
        plan=BatchPlan(
            batch_id="b",
            task="composite",
            episodes_per_config=1,
            base_seed=0,
            groups=[
                BatchGroup(
                    group_id="g",
                    seed=0,
                    configs=[str(two_step_composite_yaml)],
                )
            ],
        ),
        group_id="g",
        asset_root="/assets",
        output_root_dir=str(tmp_path / "out"),
        max_steps=10,
    )
    assert entries[0].evaluator_cfg.num_rounds == 2


def test_composite_round_count_cli_relative_yaml_uses_queue_length(
    two_step_composite_yaml, tmp_path, selector_cli
):
    path = tmp_path / "eval.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "policy": {"model_type": "dummy"},
                "defaults": {"asset_root": "/assets"},
                "tasks": {
                    "composite": {
                        "task_type": "composite",
                        "yaml": two_step_composite_yaml.name,
                    }
                },
            }
        )
    )
    task = selector_cli.load_eval_config(path).tasks[0]
    assert (task.num_rounds, task.yaml) == (2, str(two_step_composite_yaml))


@pytest.fixture
def selector_cli():
    root = Path(__file__).resolve().parents[4]
    path = root / "examples/manipulation-app/scripts/eval_policy.py"
    spec = importlib.util.spec_from_file_location("selector_eval_config", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


def test_load_eval_config_retired_model_gives_migration_hint(
    selector_cli, tmp_path
):
    path = tmp_path / "eval.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "policy": {
                    "model_type": "openpi",
                    "model_yaml": "removed.yaml",
                },
                "defaults": {"asset_root": "/assets"},
                "tasks": {"place": {"task_type": "place_a2b"}},
            }
        )
    )
    with pytest.raises(ValueError, match="model_type: server"):
        selector_cli.load_eval_config(path)


@pytest.mark.parametrize(
    ("defaults", "override", "expected"),
    [
        ({}, {}, ("native", False)),
        (
            {"camera_mode": "rgb_only", "negative_validation": True},
            {},
            ("rgb_only", True),
        ),
        (
            {"camera_mode": "rgb_only", "negative_validation": True},
            {"camera_mode": "native", "negative_validation": False},
            ("native", False),
        ),
        (
            {"negative_validation": False},
            {"negative_validation": True},
            ("native", True),
        ),
    ],
)
def test_selector_config_task_overrides_reach_shard_and_worker(
    selector_cli, tmp_path, defaults, override, expected
):
    path = tmp_path / "eval.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "policy": {"model_type": "dummy"},
                "defaults": {"asset_root": "/assets", **defaults},
                "tasks": {"place": {"task_type": "place_a2b", **override}},
            }
        )
    )
    config = selector_cli.load_eval_config(path)
    shard = selector_cli.prepare_evaluation_shards(config, gpu_count=1)[
        "place"
    ][0]
    restored = type(shard)(**shard.to_payload())
    worker = selector_cli.worker_task_settings(config, restored)
    assert (restored.camera_mode, restored.negative_validation) == expected
    assert (worker["camera_mode"], worker["negative_validation"]) == expected


@pytest.mark.parametrize(
    ("scope", "value"),
    [("defaults", "false"), ("task", 1), ("evaluator", None)],
)
def test_negative_validation_non_boolean_raises_value_error(
    selector_cli, tmp_path, scope, value
):
    if scope == "evaluator":
        with pytest.raises(ValueError, match="negative_validation"):
            EvaluatorCfg(
                task_name="place_a2b",
                asset_root="/assets",
                negative_validation=value,
            )
        return

    defaults = {"asset_root": "/assets", "negative_validation": True}
    task = {"task_type": "place_a2b", "negative_validation": False}
    settings = defaults if scope == "defaults" else task
    settings["negative_validation"] = value
    path = tmp_path / "eval.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "policy": {"model_type": "dummy"},
                "defaults": defaults,
                "tasks": {"place": task},
            }
        )
    )
    with pytest.raises(ValueError, match="negative_validation.*bool"):
        selector_cli.load_eval_config(path)


def test_selector_config_task_overrides_reach_independent_batch_entries(
    tmp_path, selector_cli
):
    task_config = tmp_path / "task.yaml"
    task_config.write_text("{}")
    config = tmp_path / "eval.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "policy": {"model_type": "dummy"},
                "defaults": {
                    "asset_root": "/assets",
                    "swap": {
                        "enabled": True,
                        "selector": "random",
                        "swap_per_scene": 5,
                    },
                },
                "tasks": {
                    name: {"task_type": "pick_category", **fields}
                    for name, fields in {
                        "inherited": {},
                        "empty": {"swap": {}},
                        "override": {"swap": {"selector": "round_robin"}},
                        "disabled": {"swap": {"enabled": False}},
                        "cleared": {"swap": None},
                    }.items()
                },
            },
            sort_keys=False,
        )
    )
    tasks = selector_cli.load_eval_config(config).tasks
    swaps = []
    for task in tasks:
        entries = build_evaluator_cfgs_for_group(
            plan=BatchPlan(
                batch_id="b",
                task=task.task_type,
                episodes_per_config=5,
                base_seed=42,
                groups=[
                    BatchGroup(
                        group_id="g", seed=42, configs=[str(task_config)]
                    )
                ],
            ),
            group_id="g",
            asset_root=task.asset_root,
            output_root_dir=str(tmp_path / "out" / task.name),
            max_steps=1,
            swap=task.swap.to_evaluator_config(SwapConfig),
        )
        swaps.append(entries[0].evaluator_cfg.swap)
    assert [
        (swap.enabled, swap.selector, swap.swap_per_scene) for swap in swaps
    ] == [
        (True, "random", 5),
        (True, "random", 5),
        (True, "round_robin", 5),
        (False, "random", 5),
        (False, "random", 1),
    ]
    swaps[0].selector = "round_robin"
    assert swaps[1].selector == tasks[0].swap.selector == "random"


@pytest.mark.parametrize("selector", ["invalid", None, 1, [], {}])
def test_selector_config_unknown_strategy_raises_error(
    tmp_path, selector_cli, selector
):
    path = tmp_path / "eval.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "policy": {"model_type": "dummy"},
                "defaults": {"asset_root": "/assets"},
                "tasks": {
                    "pick": {
                        "task_type": "pick_category",
                        "swap": {"selector": selector},
                    }
                },
            }
        )
    )
    with pytest.raises(SystemExit, match="swap.selector"):
        selector_cli.load_eval_config(path)
    with pytest.raises(ValueError, match="selector"):
        SwapConfig(selector=selector)


@pytest.mark.parametrize("swap_fields", [{}, {"swap_per_scene": 1}])
def test_selector_config_omitted_strategy_uses_random_with_one_episode(
    tmp_path, selector_cli, swap_fields
):
    path = tmp_path / "eval.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "policy": {"model_type": "dummy"},
                "defaults": {"asset_root": "/assets"},
                "tasks": {
                    "pick": {
                        "task_type": "pick_category",
                        "swap": {"enabled": True, **swap_fields},
                    }
                },
            }
        )
    )
    swap = selector_cli.load_eval_config(path).tasks[0].swap
    assert swap.to_evaluator_config(SwapConfig) == SwapConfig(
        enabled=True, selector="random", swap_per_scene=1
    )
    defaults = SwapConfig(enabled=True)
    assert (defaults.selector, defaults.swap_per_scene) == ("random", 1)


def test_round_config_omitted_count_defaults_to_one(tmp_path, selector_cli):
    path = tmp_path / "eval.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "policy": {"model_type": "dummy"},
                "defaults": {"asset_root": "/assets"},
                "tasks": {"place": {"task_type": "place_a2b"}},
            }
        )
    )
    assert selector_cli.load_eval_config(path).tasks[0].num_rounds == 1


@pytest.mark.parametrize("num_rounds", [0, -1, True, 1.5, "2", None])
@pytest.mark.parametrize("scope", ["defaults", "task"])
def test_round_config_invalid_count_raises_error(
    tmp_path, selector_cli, num_rounds, scope
):
    defaults = {"asset_root": "/assets"}
    task = {"task_type": "place_a2b"}
    settings = defaults if scope == "defaults" else task
    settings["num_rounds"] = num_rounds
    path = tmp_path / "eval.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "policy": {"model_type": "dummy"},
                "defaults": defaults,
                "tasks": {"place": task},
            }
        )
    )
    with pytest.raises(
        ValueError, match="num_rounds must be a positive integer"
    ):
        selector_cli.load_eval_config(path)


@pytest.mark.parametrize("num_rounds", [0, -1, True, 1.5, "2", None])
def test_evaluator_config_invalid_round_count_raises_error(num_rounds):
    with pytest.raises(
        ValueError,
        match=(
            r"num_rounds\s+Input should be"
            r"|num_rounds must be a positive integer"
        ),
    ):
        EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=num_rounds,
        )


def test_evaluator_config_omitted_round_count_defaults_to_one():
    config = EvaluatorCfg(task_name="place_a2b", asset_root="/assets")
    assert config.num_rounds == 1


def test_round_budgets_task_override_reaches_batch_entries(
    tmp_path, selector_cli
):
    task_yaml = tmp_path / "task.yaml"
    task_yaml.write_text("{}\n")
    path = tmp_path / "eval.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "policy": {"model_type": "dummy"},
                "defaults": {
                    "asset_root": "/assets",
                    "num_rounds": 2,
                    "subtask_max_steps": [2, None],
                },
                "tasks": {
                    "inherited": {"task_type": "place_a2b"},
                    "override": {
                        "task_type": "place_a2b",
                        "num_rounds": 3,
                        "subtask_max_steps": [3, 4, 5],
                    },
                    "cleared": {
                        "task_type": "place_a2b",
                        "subtask_max_steps": None,
                    },
                },
            },
            sort_keys=False,
        )
    )
    configs = []
    for task in selector_cli.load_eval_config(path).tasks:
        entries = build_evaluator_cfgs_for_group(
            plan=BatchPlan(
                batch_id="b",
                task=task.task_type,
                episodes_per_config=1,
                base_seed=0,
                groups=[BatchGroup("g", 0, [str(task_yaml)])],
            ),
            group_id="g",
            asset_root=task.asset_root,
            output_root_dir=str(tmp_path / task.name),
            max_steps=10,
            num_rounds=task.num_rounds,
            subtask_max_steps=task.subtask_max_steps,
        )
        configs.extend(
            (
                entry.evaluator_cfg.num_rounds,
                entry.evaluator_cfg.subtask_max_steps,
            )
            for entry in entries
        )
    assert configs == [(2, [2, None]), (3, [3, 4, 5]), (2, None)]


@pytest.mark.parametrize("scope", ["evaluator", "task", "defaults"])
@pytest.mark.parametrize(
    ("num_rounds", "budgets"),
    [
        (1, [1]),
        (2, [1]),
        (2, [0, None]),
        (2, [True, None]),
        (2, [1.5, None]),
        (2, ["2", None]),
        (2, "2,3"),
    ],
)
def test_round_budgets_invalid_config_raises_value_error(
    tmp_path, selector_cli, scope, num_rounds, budgets
):
    if scope == "evaluator":
        with pytest.raises(
            ValueError,
            match=(
                r"subtask_max_steps[.\d]*\s+Input should be"
                r"|subtask_max_steps (must be|requires|length)"
            ),
        ):
            EvaluatorCfg(
                task_name="place_a2b",
                asset_root="/assets",
                num_rounds=num_rounds,
                subtask_max_steps=budgets,
            )
    else:
        defaults = {"asset_root": "/assets", "num_rounds": num_rounds}
        task = {"task_type": "place_a2b"}
        settings = defaults if scope == "defaults" else task
        settings["subtask_max_steps"] = budgets
        path = tmp_path / "eval.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "policy": {"model_type": "dummy"},
                    "defaults": defaults,
                    "tasks": {"place": task},
                }
            )
        )
        with pytest.raises(
            ValueError,
            match=r"subtask_max_steps (must be|requires|length)",
        ):
            selector_cli.load_eval_config(path)


@pytest.mark.parametrize("scope", ["evaluator", "task", "defaults"])
def test_subtask_config_multiround_swap_enabled_raises_value_error(
    tmp_path, selector_cli, scope
):
    if scope == "evaluator":
        with pytest.raises(ValueError, match="num_rounds > 1.*swap"):
            EvaluatorCfg(
                task_name="place_a2b",
                asset_root="/assets",
                num_rounds=2,
                swap=SwapConfig(enabled=True),
            )
        return

    defaults = {"asset_root": "/assets", "num_rounds": 2}
    task = {"task_type": "place_a2b"}
    settings = defaults if scope == "defaults" else task
    settings["swap"] = {"enabled": True}
    path = tmp_path / "eval.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "policy": {"model_type": "dummy"},
                "defaults": defaults,
                "tasks": {"place": task},
            }
        )
    )
    with pytest.raises(ValueError, match="num_rounds > 1.*swap"):
        selector_cli.load_eval_config(path)
