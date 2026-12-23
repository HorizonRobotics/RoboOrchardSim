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

"""Shared task-event configuration composition helpers."""

from robo_orchard_core.envs.managers.events.event_term import EventTermBaseCfg

from robo_orchard_sim.ext.envs.managers.events.camera_pose_reset import (
    CameraPoseResetTermCfg,
)
from robo_orchard_sim.orchard_env.task_templates.task_params import (
    TaskCameraResetConfig,
)


def build_camera_reset_terms(
    config: TaskCameraResetConfig | None,
) -> dict[str, EventTermBaseCfg]:
    """Compose optional camera reset terms without selecting scene cameras."""
    if config is None or not config.enable:
        return {}
    return {
        "camera_reset_event": CameraPoseResetTermCfg(
            trigger_topic="reset",
            pose_ranges=config.pose_ranges,
            camera_pose_ranges=config.camera_pose_ranges,
        ),
    }
