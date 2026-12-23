# Project RoboOrchard
#
# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Camera output modes shared by environment and evaluation configurations."""

from typing import Literal

CameraMode = Literal["native", "rgb_only"]


def parse_camera_mode(
    value: object, *, field: str = "camera_mode"
) -> CameraMode:
    """Validate the camera mode from a non-Pydantic configuration."""
    if value == "native":
        return "native"
    if value == "rgb_only":
        return "rgb_only"
    raise ValueError(f"{field} must be native or rgb_only, got {value!r}")
