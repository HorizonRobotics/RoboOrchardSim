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

"""Compile real source geometry and metadata to one reusable YAML."""

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def generation_case(generated_scene_case, tmp_path):
    cabinet = {
        "object": {"category": "cabinet"},
        "part": {"kind": "drawer", "selector": "top"},
    }
    path = tmp_path / "candidate.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "scene": {
                    "type": "generated_usd",
                    "params": {
                        "usd_path": str(generated_scene_case.source_path)
                    },
                },
                "embodiment": {"type": "panda_droid"},
                "task": {
                    "params": {
                        "full_instruction": (
                            "open top drawer, put left banana in it, close it"
                        ),
                        "subtask_queue": [
                            {
                                "id": "open",
                                "task_type": "affordance",
                                "instruction": "open the top drawer",
                                "role_queries": {
                                    "primary": {**cabinet, "operation": "open"}
                                },
                            },
                            {
                                "id": "place",
                                "task_type": "place_a2b",
                                "instruction": "put left banana in it",
                                "role_queries": {
                                    "pick": {
                                        "object": {
                                            "category": "banana",
                                            "selector": "left",
                                        }
                                    },
                                    "place": {
                                        "previous": {
                                            "step_id": "open",
                                            "role_id": "primary",
                                        }
                                    },
                                },
                            },
                            {
                                "id": "close",
                                "task_type": "affordance",
                                "instruction": "close it",
                                "role_queries": {
                                    "primary": {
                                        "previous": {
                                            "step_id": "open",
                                            "role_id": "primary",
                                        },
                                        "operation": "close",
                                    }
                                },
                            },
                        ],
                    }
                },
            },
            sort_keys=False,
        )
    )
    return generated_scene_case, path, tmp_path / "final.yaml"


def test_composite_generation_final_parameters_exclude_instruction_mode(
    generation_case,
):
    from robo_orchard_sim.benchmark.composite.generation import (
        generate_composite_task,
    )

    scene, candidate, output = generation_case
    generated = generate_composite_task(candidate, output, scene.registry)
    params = yaml.safe_load(generated.read_text())["task"]["params"]
    assert "instruction_mode" not in params


def test_composite_generation_instruction_whitespace_returns_single_line(
    generation_case,
):
    from robo_orchard_sim.benchmark.composite.generation import (
        generate_composite_task,
    )

    scene, candidate, output = generation_case
    separator = "\r\n \t\n"
    payload = yaml.safe_load(candidate.read_text())
    params = payload["task"]["params"]
    expected_full = params["full_instruction"]
    expected_nodes = tuple(
        node["instruction"] for node in params["subtask_queue"]
    )
    params["full_instruction"] = (
        separator + separator.join(expected_full.split()) + separator
    )
    for node in params["subtask_queue"]:
        node["instruction"] = (
            separator + separator.join(node["instruction"].split()) + separator
        )
    candidate.write_text(yaml.safe_dump(payload, sort_keys=False))

    generated = generate_composite_task(candidate, output, scene.registry)
    result = yaml.safe_load(generated.read_text())["task"]["params"]

    assert (
        result["full_instruction"],
        tuple(node["instruction"] for node in result["subtask_queue"]),
    ) == (expected_full, expected_nodes)


def test_composite_generation_literal_escape_sequences_are_preserved(
    generation_case,
):
    from robo_orchard_sim.benchmark.composite.generation import (
        generate_composite_task,
    )

    scene, candidate, output = generation_case
    instruction = "Keep literal \\n and \\t sequences."
    payload = yaml.safe_load(candidate.read_text())
    params = payload["task"]["params"]
    params["full_instruction"] = instruction
    for node in params["subtask_queue"]:
        node["instruction"] = instruction
    candidate.write_text(yaml.safe_dump(payload, sort_keys=False))

    generated = generate_composite_task(candidate, output, scene.registry)
    result = yaml.safe_load(generated.read_text())["task"]["params"]

    assert (
        result["full_instruction"],
        tuple(node["instruction"] for node in result["subtask_queue"]),
    ) == (instruction, (instruction,) * len(params["subtask_queue"]))


def test_composite_generation_valid_queries_writes_only_resolved_bindings(
    generation_case,
):
    from robo_orchard_sim.benchmark.composite.config import (
        load_composite_params,
    )
    from robo_orchard_sim.benchmark.composite.generation import (
        generate_composite_task,
    )
    from robo_orchard_sim.task_components.role_registry import TargetRef

    scene, candidate, output = generation_case
    source_bytes = scene.source_path.read_bytes()
    result = generate_composite_task(candidate, output, scene.registry)
    params = load_composite_params(result)
    assert [node.role_bindings for node in params.subtask_queue] == [
        {"primary": TargetRef("objects/drawer", "upper drawer", "open")},
        {
            "pick": TargetRef("objects/banana"),
            "place": TargetRef("objects/drawer", "upper drawer"),
        },
        {"primary": TargetRef("objects/drawer", "upper drawer", "close")},
    ]
    assert (
        "role_queries" in output.read_text(),
        "__config_type__" in output.read_text(),
        scene.source_path.read_bytes(),
    ) == (False, False, source_bytes)


@pytest.mark.parametrize(
    ("embodiment_overrides", "expected_embodiment"),
    [
        (
            {},
            {
                "type": "panda_droid",
                "initial_pos": [0.0, 0.0, 0.0],
                "init_joint_noise_std": 0.05,
                "params": {},
            },
        ),
        (
            {"initial_pos": [0.1, 0.2, 0.3], "init_joint_noise_std": 0.0},
            {
                "type": "panda_droid",
                "initial_pos": [0.1, 0.2, 0.3],
                "init_joint_noise_std": 0.0,
                "params": {},
            },
        ),
        (
            {
                "initial_pos": [0.1, 0.2, 0.3],
                "init_joint_noise_std": 0.03,
                "params": {
                    "initial_pos": [0.2, 0.3, 0.4],
                    "init_joint_noise_std": 0.02,
                    "enable_cameras": False,
                },
            },
            {
                "type": "panda_droid",
                "initial_pos": [0.1, 0.2, 0.3],
                "init_joint_noise_std": 0.03,
                "params": {
                    "initial_pos": [0.2, 0.3, 0.4],
                    "init_joint_noise_std": 0.02,
                    "enable_cameras": False,
                },
            },
        ),
    ],
    ids=["defaults", "explicit-zero", "precedence"],
)
def test_composite_generation_embodiment_settings_writes_effective_values(
    generation_case, embodiment_overrides, expected_embodiment
):
    from robo_orchard_sim.benchmark.composite.generation import (
        generate_composite_task,
    )

    scene, candidate, output = generation_case
    payload = yaml.safe_load(candidate.read_text())
    payload["embodiment"].update(embodiment_overrides)
    candidate.write_text(yaml.safe_dump(payload, sort_keys=False))

    result = generate_composite_task(candidate, output, scene.registry)

    assert yaml.safe_load(result.read_text())["embodiment"] == (
        expected_embodiment
    )


@pytest.mark.parametrize(
    ("embodiment_overrides", "expected_overrides"),
    [
        ({}, {}),
        (
            {
                "initial_pos": [0.0, 0.0, 0.0],
                "init_joint_noise_std": 0.0,
                "init_joint_pos": {"left_joint1": 0.0},
            },
            {
                "initial_pos": [0.0, 0.0, 0.0],
                "init_joint_noise_std": 0.0,
                "init_joint_pos": {"left_joint1": 0.0},
            },
        ),
        (
            {
                "initial_pos": [0.0, 0.0, 0.0],
                "init_joint_noise_std": 0.0,
                "init_joint_pos": {},
                "params": {
                    "initial_pos": [0.1, 0.2, 0.3],
                    "init_joint_noise_std": 0.02,
                    "init_joint_pos": {"right_joint1": 0.1},
                },
            },
            {
                "initial_pos": [0.0, 0.0, 0.0],
                "init_joint_noise_std": 0.0,
                "init_joint_pos": {},
                "params": {
                    "initial_pos": [0.1, 0.2, 0.3],
                    "init_joint_noise_std": 0.02,
                    "init_joint_pos": {"right_joint1": 0.1},
                },
            },
        ),
    ],
    ids=["defaults", "explicit-zero", "precedence"],
)
def test_composite_generation_dualarm_initialization_writes_effective_values(
    generation_case, embodiment_overrides, expected_overrides
):
    from robo_orchard_sim.benchmark.composite.generation import (
        generate_composite_task,
    )

    reference = Path(__file__).resolve().parents[4] / (
        "robo_orchard_sim/benchmark/manipulation/semantic_pick/configs/"
        "pick_category.yaml"
    )
    expected = yaml.safe_load(reference.read_text())["embodiment"]
    expected.update({"params": {}, **expected_overrides})
    scene, candidate, output = generation_case
    payload = yaml.safe_load(candidate.read_text())
    payload["embodiment"] = {"type": "dualarm_piperx", **embodiment_overrides}
    candidate.write_text(yaml.safe_dump(payload, sort_keys=False))

    result = generate_composite_task(candidate, output, scene.registry)

    assert yaml.safe_load(result.read_text())["embodiment"] == expected


def test_composite_generation_same_scene_publishes_independent_index_configs(
    generation_case,
):
    from robo_orchard_sim.benchmark.composite.generation import (
        generate_composite_task,
    )
    from robo_orchard_sim.benchmark.composite.task_index import (
        append_task_index,
        load_task_index,
    )

    scene, candidate, output = generation_case
    first = generate_composite_task(candidate, output, scene.registry)
    second = generate_composite_task(
        candidate, output.with_name("second.yaml"), scene.registry
    )
    index = output.parent / scene.source_path.stem / "task_index.yaml"
    append_task_index(index, first)
    append_task_index(index, second)
    loaded = load_task_index(index)
    assert (
        loaded.usd_path,
        tuple(
            (index.parent / entry["yaml"]).resolve()
            for entry in loaded.configs
        ),
    ) == (scene.source_path.resolve(), (first.resolve(), second.resolve()))


def test_composite_generation_existing_output_is_not_overwritten(
    generation_case,
):
    from robo_orchard_sim.benchmark.composite.generation import (
        generate_composite_task,
    )

    scene, candidate, output = generation_case
    output.write_text("user content")
    with pytest.raises(FileExistsError):
        generate_composite_task(candidate, output, scene.registry)
    assert output.read_text() == "user content"


@pytest.mark.parametrize(
    "change",
    [
        "ambiguous",
        "role_bindings",
        "unknown_role",
        "bad_embodiment",
        "unsupported_query",
    ],
)
def test_composite_generation_invalid_candidate_creates_no_output(
    generation_case, change
):
    from robo_orchard_sim.benchmark.composite.generation import (
        generate_composite_task,
    )

    scene, candidate, output = generation_case
    payload = yaml.safe_load(candidate.read_text())
    node = payload["task"]["params"]["subtask_queue"][1]
    if change == "ambiguous":
        node["role_queries"]["pick"]["object"].pop("selector")
    elif change == "role_bindings":
        node["role_bindings"] = {"pick": {"scene_name": "objects/banana"}}
    elif change == "unknown_role":
        node["role_queries"]["anything"] = node["role_queries"].pop("pick")
    elif change == "bad_embodiment":
        payload["embodiment"]["type"] = "nonexistent"
    else:
        node["role_queries"]["pick"]["object"]["selector"] = "second"
    candidate.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError):
        generate_composite_task(candidate, output, scene.registry)
    assert not output.exists()


def test_composite_generation_rechecks_geometry_after_resolve(generation_case):
    from pxr import Gf, Usd, UsdGeom

    from robo_orchard_sim.benchmark.composite.config import (
        load_composite_params,
    )
    from robo_orchard_sim.benchmark.composite.generation import (
        generate_composite_task,
        resolve_candidate,
    )

    scene, candidate, output = generation_case
    resolve_candidate(candidate, scene.registry)
    stage = Usd.Stage.Open(str(scene.source_path))
    UsdGeom.Xformable(
        stage.GetPrimAtPath("/World/Objects/banana_right")
    ).GetOrderedXformOps()[0].Set(Gf.Vec3d(0.5, 0.6, 0.5))
    stage.GetRootLayer().Save()
    generate_composite_task(candidate, output, scene.registry)
    assert (
        load_composite_params(output)
        .subtask_queue[1]
        .role_bindings["pick"]
        .scene_name
        == "objects/banana_right"
    )


def test_composite_inspect_part_center_uses_geometry_not_body_origin(
    generated_scene_case,
):
    from pxr import Gf, Usd, UsdGeom

    from robo_orchard_sim.benchmark.composite.generation import inspect_scene

    case = generated_scene_case
    stage = Usd.Stage.Open(str(case.source_path))
    body = stage.GetPrimAtPath("/World/Objects/drawer/Asset/desktop_drawer_1")
    body.SetTypeName("Xform")
    cube = UsdGeom.Cube.Define(stage, str(body.GetPath()) + "/geometry")
    cube.CreateSizeAttr(0.1)
    cube.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 2.0))
    stage.GetRootLayer().Save()
    result = inspect_scene(case.source_path, case.registry)
    drawer = next(
        item
        for item in result["instances"]
        if item["scene_name"] == "objects/drawer"
    )
    lower = next(
        item
        for item in drawer["parts"]
        if item["semantic_name"] == "lower drawer"
    )
    assert lower["center_world"][2] == pytest.approx(2.6)
