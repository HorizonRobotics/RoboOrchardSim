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

"""Reset camera mounts with non-accumulating parent-frame pose noise."""

from __future__ import annotations
import math
from collections.abc import Sequence
from typing import Annotated, Literal

import torch
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul
from pydantic import AfterValidator, ConfigDict, Field
from robo_orchard_core.envs.managers.events.event_term import (
    EventTermBase,
    EventTermBaseCfg,
)

from robo_orchard_sim.ext.cfg_wrappers.managers.scene_entity_cfg import (
    SceneEntityCfg,
)
from robo_orchard_sim.ext.envs.manager_based_env import (
    IsaacManagerBasedEnvType_co,
    ResetEvent,
)
from robo_orchard_sim.ext.models.sensors.camera import (
    Camera,
    CameraMountType,
    TiledCamera,
)
from robo_orchard_sim.utils.config import ClassType_co

__all__ = ["CameraPoseRange", "CameraPoseResetTerm", "CameraPoseResetTermCfg"]

_PoseAxis = Literal["x", "y", "z", "roll", "pitch", "yaw"]
_POSE_AXES: tuple[_PoseAxis, ...] = ("x", "y", "z", "roll", "pitch", "yaw")


def _validate_pose_range(
    value: dict[_PoseAxis, tuple[float, float]],
) -> dict[_PoseAxis, tuple[float, float]]:
    """Reject non-finite or reversed per-axis sampling intervals."""
    for axis, (lower, upper) in value.items():
        if not math.isfinite(lower) or not math.isfinite(upper):
            raise ValueError(f"Camera pose range '{axis}' must be finite.")
        if lower > upper:
            raise ValueError(
                f"Camera pose range '{axis}' lower bound exceeds upper."
            )
    return value


CameraPoseRange = Annotated[
    dict[_PoseAxis, tuple[float, float]],
    AfterValidator(_validate_pose_range),
]
"""Validated parent-frame offsets shared by runtime and task configuration."""


class CameraPoseResetTerm(
    EventTermBase[
        ResetEvent, IsaacManagerBasedEnvType_co, "CameraPoseResetTermCfg"
    ],
):
    """Independently perturb camera mounts from their initial local poses.

    Translation is expressed in parent axes, in meters. Rotation is an XYZ
    Euler perturbation in radians, left-multiplied onto the nominal mount
    orientation about the camera's optical center. Parent attachment and
    camera intrinsics are not changed.
    """

    def __init__(
        self, cfg: CameraPoseResetTermCfg, env: IsaacManagerBasedEnvType_co
    ):
        super().__init__(cfg, env)
        if cfg.asset_cfgs is None:
            candidates = sorted(env.scene.sensors.items())
            cameras = [
                (name, sensor)
                for name, sensor in candidates
                if isinstance(sensor, (Camera, TiledCamera))
            ]
        else:
            cameras = []
            for asset_cfg in sorted(
                cfg.asset_cfgs, key=lambda item: item.name
            ):
                sensor = env.scene[asset_cfg.name]
                if not isinstance(sensor, (Camera, TiledCamera)):
                    raise TypeError(
                        f"Asset '{asset_cfg.name}' is not a supported camera."
                    )
                cameras.append((asset_cfg.name, sensor))

        unknown = set(cfg.camera_pose_ranges) - {name for name, _ in cameras}
        if unknown:
            raise ValueError(
                "Camera pose overrides do not name selected cameras: "
                + ", ".join(sorted(unknown))
            )

        self._mounts = []
        for name, camera in cameras:
            positions, orientations = camera.get_local_poses(
                convention="opengl"
            )
            if name in cfg.camera_pose_ranges:
                pose_range = cfg.camera_pose_ranges[name]
            elif camera.mount_type in cfg.pose_ranges:
                pose_range = cfg.pose_ranges[camera.mount_type]
            else:
                raise ValueError(
                    "No camera pose range for mount type "
                    f"'{camera.mount_type}' of camera '{name}'."
                )
            bounds = torch.tensor(
                [pose_range.get(axis, (0.0, 0.0)) for axis in _POSE_AXES],
                dtype=torch.float32,
            )
            self._mounts.append((camera, positions, orientations, bounds))

        self._generator = torch.Generator(device="cpu")

    def __call__(self, event_msg: ResetEvent) -> None:
        """Apply new mount noise only to the environments being reset."""
        env_ids = (
            list(range(self._env.num_envs))
            if event_msg.env_ids is None
            else list(event_msg.env_ids)
        )
        if not env_ids or not self._mounts:
            return
        if any(index < 0 or index >= self._env.num_envs for index in env_ids):
            raise ValueError("Camera reset env_ids are outside the scene.")
        if event_msg.seed is not None:
            self._generator.manual_seed(event_msg.seed)

        for (
            camera,
            nominal_positions,
            nominal_orientations,
            bounds,
        ) in self._mounts:
            lower = bounds[:, 0]
            width = bounds[:, 1] - lower
            samples = lower + width * torch.rand(
                (len(env_ids), 6), generator=self._generator
            )
            samples = samples.to(
                device=nominal_positions.device, dtype=nominal_positions.dtype
            )
            delta_rotation = quat_from_euler_xyz(
                samples[:, 3], samples[:, 4], samples[:, 5]
            )
            orientations = quat_mul(
                delta_rotation, nominal_orientations[env_ids]
            )
            orientations = orientations / orientations.norm(
                dim=-1, keepdim=True
            )
            camera.set_local_poses(
                positions=nominal_positions[env_ids] + samples[:, :3],
                orientations=orientations,
                env_ids=env_ids,
                convention="opengl",
            )
        event_msg.rerender_required = True

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Keep the nominal mounts and RNG state across episode resets."""


class CameraPoseResetTermCfg(
    EventTermBaseCfg[CameraPoseResetTerm, SceneEntityCfg]
):
    """Select complete ranges by camera name, otherwise installation type.

    With no asset selection, all supported scene cameras are discovered.
    Missing pose axes have zero noise. Empty ranges restore the nominal pose.
    Task presets supply the default randomization policy in task_params.py.
    Named ranges replace the entire type range; there is no axis inheritance.
    Missing installation types and names outside selected cameras are errors.
    """

    class_type: ClassType_co[CameraPoseResetTerm] = CameraPoseResetTerm
    model_config = ConfigDict(extra="forbid")

    pose_ranges: dict[CameraMountType, CameraPoseRange] = Field(
        default_factory=lambda: {"external": {}, "wrist": {}}
    )
    camera_pose_ranges: dict[str, CameraPoseRange] = Field(
        default_factory=dict
    )
    """Optional complete ranges keyed by full scene camera names."""
