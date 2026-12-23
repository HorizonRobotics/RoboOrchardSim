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

"""Coordinate conversion at the selected asset boundary."""

import math

import pytest

from robo_orchard_sim.scene_generation.core.solver import Bounds, root_pose


def test_bounds_scaled_cfg_corners_preserves_effective_dimensions():
    bounds = Bounds((2.0, -4.0, 0.0), (6.0, 4.0, 2.0))
    assert bounds.dimensions == (4.0, 8.0, 2.0)
    assert bounds.center == (4.0, 0.0, 1.0)


@pytest.mark.parametrize(
    "lower,upper",
    [
        ((0, 0, 0), (0, 1, 1)),
        ((0, 0, 0), (1, math.nan, 1)),
        ((2, 0, 0), (1, 1, 1)),
    ],
)
def test_bounds_invalid_corners_raises_value_error(lower, upper):
    with pytest.raises(ValueError, match="bounds"):
        Bounds(lower, upper)


def test_root_pose_offset_origin_rotates_center_and_preserves_solved_height():
    position, quaternion = root_pose(
        (0.4, 0.2, 1.5), (1.0, 0.0, 0.25), yaw=90.0
    )
    assert position == pytest.approx((0.4, -0.8, 1.25))
    assert quaternion == pytest.approx((2**-0.5, 0.0, 0.0, 2**-0.5))
