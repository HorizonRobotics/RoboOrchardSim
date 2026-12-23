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

"""Public regression coverage for explicit poses and physical placement."""

import itertools
import math
import random

import pytest

from robo_orchard_sim.scene_generation.core import (
    ObjectState,
    PhysicalSolver,
    parse_predicates_from_dict,
)
from robo_orchard_sim.scene_generation.core.solver import solve_layout


@pytest.mark.parametrize(
    ("direction", "expected_yaw"),
    [("left", 180.0), ("right", 0.0), ("front", 90.0), ("back", 270.0)],
)
def test_solve_layout_explicit_facing_returns_requested_yaw(
    direction, expected_yaw
):
    state = solve_layout(
        {"cup": (0.1, 0.1, 0.1)},
        [
            {"type": "place-on-base", "object": "cup", "x": 0, "y": 0},
            {"type": f"facing-{direction}", "object": "cup"},
        ],
        (-0.5, 0.5, -0.5, 0.5),
        rng=random.Random(1),
    )["cup"]
    assert state.yaw == expected_yaw


@pytest.mark.parametrize(
    "orientations",
    [("random-rot", "facing-front"), ("facing-front", "random-rot")],
)
def test_solve_layout_random_and_facing_returns_explicit_orientation(
    orientations,
):
    state = solve_layout(
        {"cup": (0.1, 0.1, 0.1)},
        [
            {"type": "place-on-base", "object": "cup", "x": 0, "y": 0},
            *(
                {"type": orientation, "object": "cup"}
                for orientation in orientations
            ),
        ],
        (-0.5, 0.5, -0.5, 0.5),
        rng=random.Random(1),
    )["cup"]
    assert state.yaw == 90.0


@pytest.mark.parametrize(
    "table_bounds", [(0.25, 0.85, -0.4, 0.4), (1, 2, 1, 2)]
)
def test_solve_layout_anywhere_shifted_table_keeps_footprint_inside(
    table_bounds,
):
    dimensions = (0.1, 0.1, 0.1)
    state = solve_layout(
        {"cup": dimensions},
        [{"type": "place-anywhere", "object": "cup"}],
        table_bounds,
        rng=random.Random(1),
    )["cup"]
    angle = math.radians(state.yaw)
    half_width = (
        dimensions[0] * abs(math.cos(angle))
        + dimensions[1] * abs(math.sin(angle))
    ) / 2
    half_depth = (
        dimensions[0] * abs(math.sin(angle))
        + dimensions[1] * abs(math.cos(angle))
    ) / 2
    assert (
        table_bounds[0] <= state.x - half_width
        and state.x + half_width <= table_bounds[1]
        and table_bounds[2] <= state.y - half_depth
        and state.y + half_depth <= table_bounds[3]
    )


def test_solve_layout_anywhere_rotated_rectangle_fits_narrow_table():
    state = solve_layout(
        {"box": (0.3, 0.08, 0.05)},
        [
            {"type": "place-anywhere", "object": "box"},
            {"type": "facing-front", "object": "box"},
        ],
        (1, 1.18, 2, 2.4),
        rng=random.Random(1),
    )["box"]
    assert (
        1.04 <= state.x <= 1.14
        and 2.15 <= state.y <= 2.25
        and state.yaw == 90.0
    )


@pytest.mark.parametrize(
    ("dimensions", "direction"),
    [
        ((0.3, 0.08, 0.05), "front"),
        ((0.3, 0.08, 0.05), "back"),
        ((0.08, 0.3, 0.05), "right"),
    ],
)
def test_solve_layout_anywhere_exact_footprint_places_at_center(
    dimensions, direction
):
    predicates = [
        {"type": "place-anywhere", "object": "box"},
        {"type": f"facing-{direction}", "object": "box"},
    ]
    state = solve_layout(
        {"box": dimensions},
        predicates,
        (-0.04, 0.04, -0.15, 0.15),
        rng=random.Random(1),
    )["box"]
    assert (state.x, state.y) == pytest.approx((0, 0), abs=1e-12)


@pytest.mark.parametrize(
    ("dimensions", "yaw"),
    [
        ((0.3, 0.08, 0.05), 90.0),
        ((0.3, 0.08, 0.05), 270.0),
        ((0.08, 0.3, 0.05), 0.0),
    ],
)
def test_physical_solver_exact_footprint_preserves_existing_center(
    dimensions, yaw
):
    state = ObjectState(
        name="box",
        x=0,
        y=0,
        yaw=yaw,
        predicates=[
            parse_predicates_from_dict(
                {"type": "place-anywhere", "object": "box"}
            )
        ],
    )
    success, message = PhysicalSolver(rng=random.Random(1)).solve(
        {"box": state},
        {"box": dimensions},
        table_bounds=(-0.04, 0.04, -0.15, 0.15),
    )
    assert success, message
    assert (state.x, state.y) == pytest.approx((0, 0), abs=1e-12)


def test_solve_layout_anywhere_small_real_overflow_reports_failure():
    with pytest.raises(ValueError, match="Failed to place box anywhere"):
        solve_layout(
            {"box": (0.3, 0.08000001, 0.05)},
            [
                {"type": "place-anywhere", "object": "box"},
                {"type": "facing-front", "object": "box"},
            ],
            (-0.04, 0.04, -0.15, 0.15),
            rng=random.Random(1),
        )


def test_solve_layout_anywhere_oversized_object_reports_failure():
    with pytest.raises(ValueError, match="Failed to place box anywhere"):
        solve_layout(
            {"box": (2, 2, 0.1)},
            [{"type": "place-anywhere", "object": "box"}],
            (0, 1, 0, 1),
            rng=random.Random(1),
        )


def test_solve_layout_anywhere_occupied_table_reports_failure():
    with pytest.raises(ValueError, match="Failed to place cup anywhere"):
        solve_layout(
            {"box": (0.14, 0.14, 0.1), "cup": (0.02, 0.02, 0.02)},
            [
                {
                    "type": "place-on-base",
                    "object": "box",
                    "x": 0.05,
                    "y": 0.05,
                    "yaw": 0,
                },
                {"type": "place-anywhere", "object": "cup"},
            ],
            (0, 0.1, 0, 0.1),
            rng=random.Random(1),
        )


@pytest.mark.parametrize("order", list(itertools.permutations("abc")))
def test_solve_layout_three_level_stack_any_order_completes_placement(order):
    states = solve_layout(
        {name: (0.1, 0.1, 0.1) for name in order},
        [
            {"type": "place-on", "object": "a", "support": "b"},
            {"type": "place-on", "object": "b", "support": "c"},
            {
                "type": "place-on-base",
                "object": "c",
                "x": 0,
                "y": 0,
                "yaw": 0,
            },
        ],
        (-0.5, 0.5, -0.5, 0.5),
        rng=random.Random(128),
    )
    assert tuple(states[name].z for name in "cba") == pytest.approx(
        (0.052, 0.153, 0.254)
    )


@pytest.mark.parametrize("root_placement", ["anywhere", "contained"])
@pytest.mark.parametrize("order", list(itertools.permutations("abc")))
def test_solve_layout_stack_physical_root_any_order_completes_placement(
    order, root_placement
):
    dimensions = {
        "a": (0.06, 0.06, 0.06),
        "b": (0.12, 0.12, 0.12),
        "c": (0.2, 0.2, 0.2),
    }
    object_dims = {name: dimensions[name] for name in order}
    predicates = [
        {"type": "place-on", "object": "a", "support": "b"},
        {"type": "place-on", "object": "b", "support": "c"},
    ]
    if root_placement == "anywhere":
        predicates.append({"type": "place-anywhere", "object": "c"})
    else:
        object_dims["bowl"] = (0.5, 0.5, 0.3)
        predicates.extend(
            [
                {
                    "type": "place-on-base",
                    "object": "bowl",
                    "x": 0,
                    "y": 0,
                    "yaw": 0,
                },
                {"type": "place-in", "objects": ["c"], "container": "bowl"},
            ]
        )
    states = solve_layout(
        object_dims, predicates, (-1, 1, -1, 1), rng=random.Random(128)
    )
    assert (
        states["a"].z - states["b"].z,
        states["b"].z - states["c"].z,
    ) == pytest.approx((0.091, 0.161))


@pytest.mark.parametrize("dependency", ["stack", "containment"])
def test_solve_layout_cyclic_supports_reports_unresolved_dependencies(
    dependency,
):
    root_predicate = (
        {"type": "place-on", "object": "b", "support": "a"}
        if dependency == "stack"
        else {"type": "place-in", "objects": ["b"], "container": "a"}
    )
    with pytest.raises(ValueError, match="Unresolved support dependencies"):
        solve_layout(
            {"a": (0.1, 0.1, 0.1), "b": (0.1, 0.1, 0.1)},
            [
                {"type": "place-on", "object": "a", "support": "b"},
                root_predicate,
            ],
            (-0.5, 0.5, -0.5, 0.5),
            rng=random.Random(128),
        )


def test_physical_solver_explicit_bounds_places_object_on_shifted_table():
    state = ObjectState(
        name="cup",
        predicates=[
            parse_predicates_from_dict(
                {"type": "place-anywhere", "object": "cup"}
            )
        ],
    )
    success, message = PhysicalSolver(rng=random.Random(1)).solve(
        {"cup": state}, {"cup": (0.1, 0.1, 0.1)}, table_bounds=(1, 2, 1, 2)
    )
    assert success and 1 <= state.x <= 2 and 1 <= state.y <= 2, message
