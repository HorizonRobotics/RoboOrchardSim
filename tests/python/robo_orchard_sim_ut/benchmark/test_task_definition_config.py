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

"""Tests for TaskDefinition YAML config (asset_configs block).

Covers the resolve_asset_configs() classmethod and sanity-checks the
shipped place-a2b YAML variants so their asset_configs blocks stay
well-formed.
"""

from __future__ import annotations
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from pydantic import ValidationError

from robo_orchard_sim.benchmark import (
    registration as task_registration,
    registry as task_registry,
)
from robo_orchard_sim.benchmark.base import (
    TaskDefinition,
    TaskDefinitionConfig,
)
from robo_orchard_sim.orchard_env.assets import RigidObjectSpec, TaskAssets
from robo_orchard_sim.orchard_env.orchard_env import OrchardEnv
from robo_orchard_sim.orchard_env.task_templates.exclusion_task import (
    ExclusionTaskParams,
)
from robo_orchard_sim.task_components.instructions.base import (
    InstructionWrapper,
)
from robo_orchard_sim.task_components.instructions.counterfactual import (
    counterfactual_instruction_actors,
)

TASK_SUITE_ROOT = (
    Path(__file__).resolve().parents[4] / "robo_orchard_sim" / "benchmark"
)
EXCLUSION_PLACEMENT = {"item": "objects/banana", "receiver": "objects/plate"}
EXCLUSION_JOINT_GOAL = {
    "scene_name": "objects/drawer",
    "joint": "top",
    "position_range": (0.2, 0.4),
}


@pytest.mark.parametrize(
    ("params", "message"),
    [
        pytest.param(
            {
                "placements": (EXCLUSION_PLACEMENT,),
                "exclude": {"objects": ("objects/apple",) * 2},
            },
            "exclude.objects must not contain duplicates",
            id="duplicate-object",
        ),
        pytest.param(
            {
                "placements": (EXCLUSION_PLACEMENT,),
                "exclude": {"objects": (EXCLUSION_PLACEMENT["item"],)},
            },
            "overlaps with placement items",
            id="object-overlap",
        ),
        pytest.param(
            {"exclude": {"joints": (EXCLUSION_JOINT_GOAL,)}},
            "at least one positive goal",
            id="missing-positive-goals",
        ),
        pytest.param(
            {"joint_goals": (EXCLUSION_JOINT_GOAL,) * 2},
            "Joint goal lists must not contain duplicates",
            id="duplicate-joint-goal",
        ),
        pytest.param(
            {
                "joint_goals": (EXCLUSION_JOINT_GOAL,),
                "exclude": {"joints": (EXCLUSION_JOINT_GOAL,)},
            },
            "joint_goals overlaps with exclude.joints",
            id="joint-overlap",
        ),
    ],
)
def test_exclusion_task_params_invalid_configuration_raises_validation_error(
    params, message
):
    with pytest.raises(ValidationError, match=message):
        ExclusionTaskParams.model_validate(params)


@pytest.mark.parametrize(
    ("bounds", "message"),
    [
        pytest.param((0.4, 0.2), "must be ordered", id="reversed"),
        pytest.param((0.2, float("inf")), "finite", id="non-finite"),
    ],
)
def test_exclusion_task_params_invalid_joint_range_raises_validation_error(
    bounds, message
):
    goal = dict(EXCLUSION_JOINT_GOAL, position_range=bounds)
    with pytest.raises(ValidationError, match=message):
        ExclusionTaskParams.model_validate({"joint_goals": (goal,)})


def test_build_task_retired_spatial_pick_raises_unknown_task():
    with pytest.raises(KeyError, match="Unknown task name 'spatial_pick'"):
        task_registry.build_task("spatial_pick")


@pytest.mark.parametrize("layout", ["old_layout.json", "null"])
def test_build_task_legacy_layout_field_raises_validation_error(
    tmp_path, layout
):
    config = tmp_path / "task.yaml"
    config.write_text(f"layout: {layout}\n", encoding="utf-8")

    with pytest.raises(ValidationError, match="Fixed layout JSON support"):
        task_registry.build_task(
            "spatial_directions", resolver=Mock(), config_path=str(config)
        )


@pytest.mark.parametrize(
    "yaml_path",
    sorted((TASK_SUITE_ROOT / "manipulation").glob("*/configs/*.yaml")),
    ids=lambda path: path.relative_to(TASK_SUITE_ROOT).as_posix(),
)
def test_task_yaml_camera_reset_shipped_config_defaults_disabled(yaml_path):
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))

    assert payload["task"]["params"]["camera_reset"] == {
        "enable": False,
        "preset": "default_camera_pose",
    }


def test_build_task_camera_reset_configured_yaml_reaches_final_event_ranges(
    tmp_path,
):
    payload = {
        "scene": {"type": "plane_table"},
        "embodiment": {"type": "panda_droid"},
        "asset_configs": {"pick": {"filter": {}}},
        "task": {
            "params": {
                "camera_reset": {
                    "enable": True,
                    "preset": "default_camera_pose",
                    "pose_ranges": {"external": {"x": [-0.1, 0.2]}},
                }
            }
        },
    }
    config_path = tmp_path / "camera_reset.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    class FixedAssetResolver:
        def resolve(self, asset_configs):
            del asset_configs
            return {
                "pick": RigidObjectSpec(
                    name="target", usd_path="/tmp/target.usd"
                )
            }

    orchard_env = task_registry.build_task(
        "pick_category",
        resolver=FixedAssetResolver(),
        config_path=str(config_path),
    )
    env_cfg = orchard_env.to_isaac_env_cfg()

    assert env_cfg.events.terms["camera_reset_event"].pose_ranges == {
        "external": {"x": (-0.1, 0.2)},
        "wrist": {
            "x": (-0.002, 0.002),
            "y": (-0.002, 0.002),
            "z": (-0.002, 0.002),
            "roll": (-0.01, 0.01),
            "pitch": (-0.01, 0.01),
            "yaw": (-0.01, 0.01),
        },
    }


def _stub_task_def_with_config(yaml_path: str) -> type[TaskDefinition]:
    """Build a minimal TaskDefinition subclass pointing at a YAML."""

    class _Stub(TaskDefinition):
        namespace = "_stub"
        config_path = yaml_path

        @classmethod
        def build(cls, resolver=None, config_path=None):  # pragma: no cover
            raise NotImplementedError

    return _Stub


def test_resolve_asset_configs_reads_yaml_block(tmp_path: Path):
    yaml_path = tmp_path / "task.yaml"
    yaml_path.write_text(
        textwrap.dedent(
            """\
            asset_configs:
              pick:
                filter: {role: pick, category: apple}
                name: pick_object
              place:
                filter: {role: place}
                name: place_object
                mass: 100.0
            """
        )
    )
    cls = _stub_task_def_with_config(str(yaml_path))
    cfg = cls.resolve_asset_configs()
    assert cfg is not None
    assert set(cfg.keys()) == {"pick", "place"}
    assert cfg["pick"]["filter"] == {"role": "pick", "category": "apple"}
    assert cfg["pick"]["name"] == "pick_object"
    assert cfg["place"]["mass"] == 100.0


def test_resolve_asset_configs_returns_none_when_absent(tmp_path: Path):
    yaml_path = tmp_path / "task.yaml"
    yaml_path.write_text(
        textwrap.dedent(
            """\
            scene:
              type: room_table
            """
        )
    )
    cls = _stub_task_def_with_config(str(yaml_path))
    assert cls.resolve_asset_configs() is None


def test_resolve_asset_configs_returns_none_when_config_path_unset():
    """TaskDefinition subclasses without config_path return None."""

    class _NoConfigTask(TaskDefinition):
        namespace = "_no_config"
        # config_path intentionally left as base class default (None)

        @classmethod
        def build(cls, resolver=None, config_path=None):  # pragma: no cover
            raise NotImplementedError

    assert _NoConfigTask.resolve_asset_configs() is None


def test_task_suite_yaml_scene_backgrounds_explicit_configs_use_known_scene():
    yaml_paths = sorted(TASK_SUITE_ROOT.rglob("*.yaml"))

    scene_types = {
        path.relative_to(TASK_SUITE_ROOT).as_posix(): yaml.safe_load(
            path.read_text()
        )["scene"]["type"]
        for path in yaml_paths
        if "scene" in yaml.safe_load(path.read_text())
    }
    assert set(scene_types.values()) <= {
        "room_table",
        "room_table_workbench",
        "plane_table",
    }


@pytest.mark.parametrize(
    "yaml_name",
    ["place_a2b.yaml"],
)
def test_place_a2b_yaml_ships_valid_asset_configs(yaml_name: str):
    """The shipped place-a2b YAML must carry asset_configs.

    This test guards against accidental regressions to the YAML shape that
    `PlaceA2BTaskDefinition.build(resolver=...)` falls back to.
    """
    yaml_path = (
        Path(__file__).resolve().parents[4]
        / "robo_orchard_sim"
        / "benchmark"
        / "manipulation"
        / "place_a2b"
        / "configs"
        / yaml_name
    )
    raw = yaml.safe_load(yaml_path.read_text())
    assert "asset_configs" in raw, (
        f"{yaml_name} at {yaml_path} is missing the asset_configs block"
    )
    asset_configs = raw["asset_configs"]
    # Keys must match the roles PlaceA2BTask declares
    assert "pick" in asset_configs
    assert "place" in asset_configs
    for role in ("pick", "place"):
        entry = asset_configs[role]
        assert "filter" in entry, f"{role} entry is missing 'filter'"
        assert "prim_name" in entry, f"{role} entry is missing 'prim_name'"
        assert isinstance(entry["filter"], dict)


@pytest.mark.parametrize(
    "yaml_name",
    ["place_a2b.yaml"],
)
def test_place_a2b_yaml_ships_valid_task_pose_range(yaml_name: str):
    yaml_path = (
        Path(__file__).resolve().parents[4]
        / "robo_orchard_sim"
        / "benchmark"
        / "manipulation"
        / "place_a2b"
        / "configs"
        / yaml_name
    )
    raw = yaml.safe_load(yaml_path.read_text())

    assert "task" in raw, (
        f"{yaml_name} at {yaml_path} is missing the task block"
    )
    params = raw["task"]["params"]["pose_reset"]
    assert "pose_range" in params
    assert "min_separation" in params
    assert "mode" in params
    assert params["mode"] == "random_non_overlap"
    assert params["min_separation"] == 0.03
    pose_range = params["pose_range"]
    assert set(pose_range) == {"x", "y", "z", "roll", "pitch", "yaw"}
    for axis in pose_range.values():
        assert isinstance(axis, list)
        assert len(axis) == 2


@pytest.mark.parametrize(
    "bad_yaml",
    [
        # asset_configs not a mapping
        "asset_configs: [not, a, mapping]",
        # entry not a mapping
        "asset_configs:\n  pick: not-a-dict",
    ],
)
def test_resolve_asset_configs_rejects_malformed_shape(
    tmp_path: Path, bad_yaml: str
):
    yaml_path = tmp_path / "task.yaml"
    yaml_path.write_text(bad_yaml)
    cls = _stub_task_def_with_config(str(yaml_path))
    with pytest.raises(ValidationError):
        cls.resolve_asset_configs()


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({}, (30.0, 30.0)),
        ({"record": {}}, (30.0, 30.0)),
        ({"record": {"image_fps": 15}}, (15.0, 30.0)),
        ({"record": {"data_fps": 20}}, (30.0, 20.0)),
        ({"record": {"image_fps": 10, "data_fps": 25}}, (10.0, 25.0)),
    ],
)
def test_build_task_record_yaml_applies_independent_rates(
    tmp_path, payload, expected
) -> None:
    yaml_path = tmp_path / "task.yaml"
    yaml_path.write_text(yaml.safe_dump(payload))
    orchard_env = OrchardEnv(
        embodiment=SimpleNamespace(),
        task=SimpleNamespace(instruction=None),
    )

    class _Stub(TaskDefinition):
        namespace = f"_stub_record_{tmp_path.name}"

        @classmethod
        def build(cls, resolver=None, config_path=None):
            assert config_path == str(yaml_path)
            return orchard_env

    task_registration.register_task(_Stub)
    built = task_registration.build_task(
        _Stub.namespace,
        config_path=str(yaml_path),
    )

    assert (built.record_image_fps, built.record_data_fps) == expected


@pytest.mark.parametrize("field", ["image_fps", "data_fps"])
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_task_config_record_invalid_frequency_raises_validation_error(
    field, value
):
    with pytest.raises(ValidationError):
        TaskDefinitionConfig(record={field: value})


def test_registration_build_task_absent_instruction_binds_resolved_actor(
    monkeypatch,
) -> None:
    present = RigidObjectSpec(
        name="apple",
        uuid="present",
        usd_path="/tmp/apple.usd",
    )
    absent = RigidObjectSpec(
        name="absent_object",
        uuid="absent",
        category="orange",
        usd_path="/tmp/orange.usd",
    )
    runtime_task = SimpleNamespace(
        assets=TaskAssets(role_candidates={"pick": [present]}),
        instruction=InstructionWrapper("absent_object", template_mode="fixed"),
    )
    orchard_env = object.__new__(OrchardEnv)
    orchard_env.task = runtime_task

    class _Stub(TaskDefinition):
        namespace = "_stub_absent_instruction"

        @classmethod
        def build(cls, resolver=None, config_path=None):
            del cls, resolver, config_path
            return orchard_env

    resolver = SimpleNamespace(
        resolve_absent_referent=lambda **kwargs: absent,
    )
    monkeypatch.setitem(
        task_registration._TASK_REGISTRY,
        _Stub.namespace,
        _Stub,
    )

    built = task_registration.build_task(
        _Stub.namespace,
        resolver=resolver,
    )
    actors = counterfactual_instruction_actors(built.task)

    assert built.task.instruction.render(actors=actors) == "Pick up orange"


def test_task_definition_build_atomic_action_plan_returns_empty_list() -> None:
    class _Stub(TaskDefinition):
        namespace = "_stub_empty_plan"

        @classmethod
        def build(cls, resolver=None, config_path=None):  # pragma: no cover
            del cls, resolver, config_path
            raise NotImplementedError

    plan = _Stub.build_atomic_action_plan(object())

    assert plan == []


def test_registration_build_task_atomic_action_plan_forwards_to_definition() -> (  # noqa: E501
    None
):
    orchard_env = object()
    returned_plan = [object()]
    received_envs: list[object] = []

    class _Stub(TaskDefinition):
        namespace = "_stub_atomic_action_plan"

        @classmethod
        def build(cls, resolver=None, config_path=None):  # pragma: no cover
            del cls, resolver, config_path
            raise NotImplementedError

        @classmethod
        def build_atomic_action_plan(cls, env):
            del cls
            received_envs.append(env)
            return returned_plan

    task_registration.register_task(_Stub)

    plan = task_registration.build_task_atomic_action_plan(
        _Stub.namespace,
        orchard_env=orchard_env,
    )

    assert plan is returned_plan
    assert received_envs == [orchard_env]


def test_registry_build_task_bootstraps_and_forwards_config_path(
    monkeypatch,
) -> None:
    bootstrap_calls: list[str] = []
    forwarded_calls: list[tuple[str, object, str | None]] = []
    resolver = object()

    monkeypatch.setattr(
        task_registry,
        "_bootstrap_task_definitions",
        lambda: bootstrap_calls.append("bootstrapped"),
    )
    monkeypatch.setattr(
        task_registry,
        "_build_task",
        lambda task_name, resolver=None, config_path=None: (
            forwarded_calls.append((task_name, resolver, config_path)) or "env"
        ),
    )

    built = task_registry.build_task(
        "place_a2b",
        resolver=resolver,
        config_path="/tmp/custom.yaml",
    )

    assert built == "env"
    assert bootstrap_calls == ["bootstrapped"]
    assert forwarded_calls == [("place_a2b", resolver, "/tmp/custom.yaml")]
