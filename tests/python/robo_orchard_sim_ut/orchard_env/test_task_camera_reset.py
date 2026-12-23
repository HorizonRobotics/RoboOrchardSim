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

"""Task-level camera randomization configuration and composition coverage."""

import math
from collections.abc import Mapping

# Initialize Isaac environment types before manager-dependent task imports.
import isaaclab.envs  # noqa: F401
import pytest
from pydantic import ValidationError

from robo_orchard_sim.ext.cfg_wrappers.sim.spawners import UsdFileCfg
from robo_orchard_sim.ext.models.assets.articulation import ArticulationCfg
from robo_orchard_sim.orchard_env.assets import (
    ArticulatedObjectSpec,
    RigidObjectSpec,
    TaskAssets,
)
from robo_orchard_sim.orchard_env.task_templates.articulated.affordance_task import (  # noqa: E501
    AffordanceTask,
    AffordanceTaskParams,
)
from robo_orchard_sim.orchard_env.task_templates.articulated.close_task import (  # noqa: E501
    JointCloseTask,
)
from robo_orchard_sim.orchard_env.task_templates.articulated.joint_direction_task import (  # noqa: E501
    JointDirectionTask,
    JointDirectionTaskParams,
    JointOperationTaskParams,
)
from robo_orchard_sim.orchard_env.task_templates.articulated.open_task import (
    JointOpenTask,
)
from robo_orchard_sim.orchard_env.task_templates.pick_task import (
    PickTask,
    PickTaskParams,
)
from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
    PlaceA2BTask,
    PlaceA2BTaskParams,
)
from robo_orchard_sim.orchard_env.task_templates.spatial_task import (
    SpatialTask,
    SpatialTaskParams,
)
from robo_orchard_sim.orchard_env.task_templates.stack_cubes_task import (
    StackCubesTask,
    StackCubesTaskParams,
)
from robo_orchard_sim.orchard_env.task_templates.task_params import (
    TaskCameraResetConfig,
)

TASK_FAMILIES = (
    "pick",
    "place",
    "spatial",
    "stack",
    "affordance",
    "open",
    "close",
    "joint_direction",
)
DEFAULT_CAMERA_POSE_RANGE = {
    "x": (-0.03, 0.03),
    "y": (-0.03, 0.03),
    "z": (-0.02, 0.02),
    "roll": (-0.05, 0.05),
    "pitch": (-0.05, 0.05),
    "yaw": (-0.05, 0.05),
}
DEFAULT_WRIST_POSE_RANGE = {
    "x": (-0.002, 0.002),
    "y": (-0.002, 0.002),
    "z": (-0.002, 0.002),
    "roll": (-0.01, 0.01),
    "pitch": (-0.01, 0.01),
    "yaw": (-0.01, 0.01),
}


def _rigid(name: str) -> RigidObjectSpec:
    return RigidObjectSpec(name=name, usd_path=f"/tmp/{name}.usd")


def _task(family: str, overrides: Mapping | None = None):
    params = dict(overrides or {})
    if family == "pick":
        return PickTask(
            assets=TaskAssets(role_candidates={"pick": [_rigid("target")]}),
            params=PickTaskParams(**params),
        )
    if family == "place":
        return PlaceA2BTask(
            assets=TaskAssets(
                role_candidates={
                    "pick": [_rigid("target")],
                    "place": [_rigid("container")],
                }
            ),
            params=PlaceA2BTaskParams(**params),
        )
    if family == "spatial":
        return SpatialTask(
            assets=TaskAssets(
                role_candidates={
                    "pick_front": [_rigid("target")],
                    "ref": [_rigid("reference")],
                }
            ),
            params=SpatialTaskParams(
                pose_reset={
                    "anchor_range": {"x": [0.45, 0.6], "y": [-0.08, 0.08]},
                    "workspace": {"x": [0.25, 0.8], "y": [-0.4, 0.4]},
                    "candidates": {
                        "pick_front": {
                            "radius": [0.15, 0.4],
                            "relation": "front_of",
                            "axis": 0,
                        }
                    },
                },
                **params,
            ),
        )
    if family == "stack":
        return StackCubesTask(
            assets=TaskAssets(
                role_candidates={
                    "members": [
                        RigidObjectSpec(
                            name=f"{color}_cube",
                            usd_path=f"/tmp/{color}.usd",
                            attributes={"color": (color,)},
                        )
                        for color in ("red", "yellow", "blue", "green")
                    ]
                }
            ),
            params=StackCubesTaskParams(**params),
        )
    task_type, params_type = {
        "affordance": (AffordanceTask, AffordanceTaskParams),
        "open": (JointOpenTask, JointOperationTaskParams),
        "close": (JointCloseTask, JointOperationTaskParams),
        "joint_direction": (JointDirectionTask, JointDirectionTaskParams),
    }[family]
    return task_type(
        assets=TaskAssets(
            role_candidates={
                "primary": [
                    ArticulatedObjectSpec(
                        name="cabinet",
                        uuid="cabinet-uuid",
                        description="cabinet",
                        template_cfg=ArticulationCfg(
                            prim_path="{ENV_REGEX_NS}/cabinet",
                            spawn=UsdFileCfg(usd_path="/tmp/cabinet.usd"),
                            actuators={},
                        ),
                        joint_operations=(),
                    )
                ]
            }
        ),
        params=params_type(**params),
    )


@pytest.mark.parametrize("family", TASK_FAMILIES)
@pytest.mark.parametrize(
    "configuration",
    [
        pytest.param({}, id="omitted"),
        pytest.param({"camera_reset": {"enable": False}}, id="disabled"),
    ],
)
def test_task_camera_reset_inactive_configuration_omits_event(
    family, configuration
):
    task = _task(family, configuration)

    assert "camera_reset_event" not in task.get_event_cfg().terms


@pytest.mark.parametrize("family", TASK_FAMILIES)
def test_task_camera_reset_enabled_configuration_composes_reset_event(family):
    base_terms = _task(family).get_event_cfg().terms
    task = _task(family, {"camera_reset": {"enable": True}})

    terms = task.get_event_cfg().terms

    assert set(terms) == set(base_terms) | {"camera_reset_event"}
    assert (
        terms["camera_reset_event"].trigger_topic,
        terms["camera_reset_event"].pose_ranges,
    ) == (
        "reset",
        {
            "external": DEFAULT_CAMERA_POSE_RANGE,
            "wrist": DEFAULT_WRIST_POSE_RANGE,
        },
    )


DEFAULT_POSE_RANGES = {
    "external": DEFAULT_CAMERA_POSE_RANGE,
    "wrist": DEFAULT_WRIST_POSE_RANGE,
}


@pytest.mark.parametrize(
    "configuration,enabled,ranges,named_ranges",
    [
        ({}, False, DEFAULT_POSE_RANGES, {}),
        ({"enable": True}, True, DEFAULT_POSE_RANGES, {}),
        ({"preset": "default_camera_pose"}, False, DEFAULT_POSE_RANGES, {}),
        (
            {
                "enable": True,
                "pose_ranges": {"external": {"x": [-0.1, 0.2]}},
            },
            True,
            {**DEFAULT_POSE_RANGES, "external": {"x": (-0.1, 0.2)}},
            {},
        ),
        ({"enable": True, "preset": None}, True, {}, {}),
        (
            {
                "enable": True,
                "preset": None,
                "pose_ranges": {"wrist": {"yaw": [0.1, 0.2]}},
            },
            True,
            {"wrist": {"yaw": (0.1, 0.2)}},
            {},
        ),
        (
            {
                "enable": True,
                "camera_pose_ranges": {
                    "cameras/special": {"x": [-0.001, 0.001]},
                },
            },
            True,
            DEFAULT_POSE_RANGES,
            {"cameras/special": {"x": (-0.001, 0.001)}},
        ),
    ],
)
def test_task_camera_reset_preset_configuration_resolves_expected_payload(
    configuration, enabled, ranges, named_ranges
):
    resolved = TaskCameraResetConfig(**configuration)

    assert resolved.to_dict() == {
        "enable": enabled,
        "preset": configuration.get("preset", "default_camera_pose"),
        "pose_ranges": ranges,
        "camera_pose_ranges": named_ranges,
    }


def test_task_camera_reset_explicit_wrist_range_replaces_all_preset_axes():
    config = TaskCameraResetConfig(
        enable=True,
        preset="default_camera_pose",
        pose_ranges={"wrist": {"x": (-0.001, 0.001)}},
    )

    payload = config.to_dict()
    assert payload["pose_ranges"]["wrist"] == {"x": (-0.001, 0.001)}


@pytest.mark.parametrize(
    "unsupported",
    [
        {"enabled": True},
        {"asset_names": ["cameras/ext2_camera"]},
        {"randomize_intrinsics": True},
        {"pose_range": {"x": (-0.1, 0.1)}},
        {"pose_range_by_mount": {}},
        {"pose_range_overrides": {}},
    ],
)
def test_task_camera_reset_schema_unsupported_fields_raise_validation_error(
    unsupported,
):
    with pytest.raises(ValidationError):
        TaskCameraResetConfig(enable=True, **unsupported)


@pytest.mark.parametrize(
    "configuration",
    [
        {"preset": "unknown_camera_preset"},
        {"pose_ranges": {"unknown": {}}},
        {"pose_ranges": None},
        {"camera_pose_ranges": None},
        {"pose_ranges": {"wrist": {"invalid_axis": (0.0, 0.1)}}},
        {"pose_ranges": {"wrist": {"x": (0.2, 0.1)}}},
        {"pose_ranges": {"external": {"yaw": (0.0, math.inf)}}},
        {"camera_pose_ranges": {"cameras/special": {"x": (math.nan, 0.1)}}},
    ],
)
def test_task_camera_reset_invalid_preset_or_ranges_raise_validation_error(
    configuration,
):
    with pytest.raises(ValidationError):
        PickTaskParams(camera_reset=configuration)


def test_task_camera_reset_custom_range_mutation_preserves_input_and_preset():
    ranges = {"wrist": {"x": (-0.001, 0.001)}}
    named = {"cameras/special": {"y": (-0.01, 0.01)}}
    custom = TaskCameraResetConfig(
        enable=True,
        pose_ranges=ranges,
        camera_pose_ranges=named,
    )
    custom.pose_ranges["wrist"]["y"] = (0.3, 0.4)
    custom.camera_pose_ranges["cameras/special"]["y"] = (0.3, 0.4)
    default = TaskCameraResetConfig()

    assert (ranges, named, default.pose_ranges) == (
        {"wrist": {"x": (-0.001, 0.001)}},
        {"cameras/special": {"y": (-0.01, 0.01)}},
        DEFAULT_POSE_RANGES,
    )
