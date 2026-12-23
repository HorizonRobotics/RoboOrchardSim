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

"""Numerical layout solving, bounds and center-to-root pose conversion."""

from __future__ import annotations
import math
import random
from dataclasses import dataclass
from itertools import product

import numpy as np

from robo_orchard_sim.scene_generation.core import (
    FeedbackSystem,
    ObjectState,
    PhysicalSolver,
    PlaceOnBasePredicate,
    SpatialSolver,
    parse_predicates_from_dict,
)
from robo_orchard_sim.scene_generation.core.predicates import PhysicalPredicate


@dataclass(frozen=True)
class Bounds:
    """Effective meter bounds, with scale already applied exactly once."""

    lower: tuple[float, float, float]
    upper: tuple[float, float, float]

    def __post_init__(self):
        if (
            len(self.lower) != 3
            or len(self.upper) != 3
            or not all(
                math.isfinite(value) for value in (*self.lower, *self.upper)
            )
            or any(
                high <= low
                for low, high in zip(self.lower, self.upper, strict=True)
            )
        ):
            raise ValueError(
                "Asset bounds must be finite and have positive size"
            )

    @property
    def dimensions(self) -> tuple[float, float, float]:
        """Return width, depth and height in the effective output frame."""
        return tuple(
            high - low
            for low, high in zip(self.lower, self.upper, strict=True)
        )

    @property
    def center(self) -> tuple[float, float, float]:
        """Return the offset from the placement root to the box center."""
        return tuple(
            (high + low) / 2
            for low, high in zip(self.lower, self.upper, strict=True)
        )


def root_pose(center, offset, *, yaw=0.0, pitch=0.0, roll=0.0):
    """Convert a box-center pose to an asset-root pose (degrees, wxyz)."""
    half_yaw, half_pitch, half_roll = (
        math.radians(angle) / 2 for angle in (yaw, pitch, roll)
    )
    cos_yaw, sin_yaw = math.cos(half_yaw), math.sin(half_yaw)
    cos_pitch, sin_pitch = math.cos(half_pitch), math.sin(half_pitch)
    cos_roll, sin_roll = math.cos(half_roll), math.sin(half_roll)
    quaternion = (
        cos_roll * cos_pitch * cos_yaw + sin_roll * sin_pitch * sin_yaw,
        sin_roll * cos_pitch * cos_yaw - cos_roll * sin_pitch * sin_yaw,
        cos_roll * sin_pitch * cos_yaw + sin_roll * cos_pitch * sin_yaw,
        cos_roll * cos_pitch * sin_yaw - sin_roll * sin_pitch * cos_yaw,
    )
    vector = np.array(offset, dtype=float)
    imaginary = np.array(quaternion[1:])
    rotated = (
        vector
        + 2 * quaternion[0] * np.cross(imaginary, vector)
        + 2 * np.cross(imaginary, np.cross(imaginary, vector))
    )
    return tuple(np.asarray(center) - rotated), quaternion


def solve_layout(
    object_dims: dict[str, tuple[float, float, float]],
    predicates: list[dict],
    table_bounds: tuple[float, float, float, float],
    *,
    object_metadata: dict[str, dict] | None = None,
    rng: random.Random | None = None,
    min_object_x: float | None = None,
) -> dict[str, ObjectState]:
    """Solve placement, optionally keeping full bounds beyond world X."""
    if not object_dims:
        raise ValueError("Scene objects must not be empty")
    for dimensions in object_dims.values():
        Bounds((0.0, 0.0, 0.0), dimensions)
    if (
        len(table_bounds) != 4
        or not all(math.isfinite(value) for value in table_bounds)
        or table_bounds[0] >= table_bounds[1]
        or table_bounds[2] >= table_bounds[3]
    ):
        raise ValueError("Invalid table bounds")
    if min_object_x is not None:
        if not math.isfinite(min_object_x):
            raise ValueError("Minimum object world X must be finite")
        if min_object_x >= table_bounds[1]:
            raise ValueError(
                f"No usable table beyond world X > {min_object_x:g} m"
            )
        table_bounds = (max(table_bounds[0], min_object_x), *table_bounds[1:])
    states = {name: ObjectState(name=name) for name in object_dims}
    for predicate_dict in predicates:
        for field in ("object", "reference", "support", "container"):
            if field in predicate_dict and predicate_dict[field] not in states:
                raise ValueError(
                    f"Unknown predicate object: {predicate_dict[field]}"
                )
        for name in predicate_dict.get("objects", []):
            if name not in states:
                raise ValueError(f"Unknown predicate object: {name}")
        predicate = parse_predicates_from_dict(predicate_dict)
        if predicate.target_object not in states:
            raise ValueError(
                f"Unknown predicate object: {predicate.target_object}"
            )
        states[predicate.target_object].predicates.append(predicate)

    for name, state in states.items():
        if not state.predicates:
            state.predicates.append(PlaceOnBasePredicate(name))

    rng = rng if rng is not None else random.Random()
    success, message = SpatialSolver(
        table_bounds, rng=rng, min_object_x=min_object_x
    ).solve(states, object_dims)
    if not success:
        raise ValueError(
            FeedbackSystem.generate_solver_feedback(False, message)
        )
    for name, state in states.items():
        if state.is_fully_solved() and not any(
            isinstance(predicate, PhysicalPredicate)
            for predicate in state.predicates
        ):
            state.z = object_dims[name][2] / 2 + 0.002
            state.is_placed = True
    success, message = PhysicalSolver(rng=rng).solve(
        states, object_dims, object_metadata, table_bounds=table_bounds
    )
    if not success:
        raise ValueError(
            FeedbackSystem.generate_solver_feedback(False, message)
            + "\nShelf placement needs reliable object_metadata.shelf_levels."
        )
    grammar = FeedbackSystem.generate_grammar_feedback(states)
    if grammar:
        raise ValueError(grammar)
    for name, state in states.items():
        if not state.is_placed or state.z is None:
            raise ValueError(f"Object placement is incomplete: {name}")
        if not all(
            math.isfinite(value)
            for value in (
                state.x,
                state.y,
                state.z,
                state.yaw,
                state.pitch or 0.0,
                state.roll or 0.0,
            )
        ):
            raise ValueError(f"Object pose is not finite: {name}")
        if min_object_x is not None:
            lower_x = min(
                root_pose(
                    (state.x, state.y, state.z),
                    tuple(
                        size * sign
                        for size, sign in zip(
                            object_dims[name], signs, strict=True
                        )
                    ),
                    yaw=state.yaw,
                    pitch=state.pitch or 0.0,
                    roll=state.roll or 0.0,
                )[0][0]
                for signs in product((-0.5, 0.5), repeat=3)
            )
            if lower_x <= min_object_x:
                raise ValueError(
                    f"Object {name} must lie entirely beyond world X > "
                    f"{min_object_x:g} m; bounding-box min_x={lower_x:g}"
                )
    return states
