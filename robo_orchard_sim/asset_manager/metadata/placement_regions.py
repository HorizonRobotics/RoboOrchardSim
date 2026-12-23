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


"""Typed body-local placement regions shared by asset metadata consumers."""

from __future__ import annotations
import math

from pydantic import field_validator, model_validator
from robo_orchard_core.utils.config import Config


class PlacementRegionBounds(Config):
    """Bounds in meters in the placement anchor body's local frame."""

    min: tuple[float, float, float]
    max: tuple[float, float, float]

    @model_validator(mode="after")
    def validate_bounds(self) -> "PlacementRegionBounds":
        """Require finite ordered bounds with a nonzero XY footprint."""
        if not all(math.isfinite(value) for value in self.min + self.max):
            raise ValueError("Placement bounds must be finite")
        if any(
            lower > upper
            for lower, upper in zip(self.min, self.max, strict=True)
        ):
            raise ValueError("Placement bounds must be ordered")
        if any(self.min[axis] == self.max[axis] for axis in range(2)):
            raise ValueError("Placement bounds must have positive XY extent")
        return self


class PlacementRegionMeta(Config):
    """A named usable region anchored to a physical articulation body."""

    name: str
    anchor_link: str
    local_bounds: PlacementRegionBounds

    @field_validator("name", "anchor_link")
    @classmethod
    def validate_non_empty_name(cls, value: str) -> str:
        """Reject blank region and anchor names."""
        if not value.strip():
            raise ValueError("Placement names must be non-empty")
        return value
