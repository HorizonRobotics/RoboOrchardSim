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

"""Deterministic generation-time selection without USD or simulation."""

import math

import pytest
from pydantic import ValidationError

from robo_orchard_sim.task_components.role_registry import TargetRef


def _candidate(name, center, *, category="banana", **kwargs):
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        TargetCandidate,
    )

    return TargetCandidate(
        target=TargetRef(f"objects/{name}"),
        spec_type="usd.rigid_object",
        category=category,
        center_world=center,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        ("left", "second"),
        ("right", "first"),
        ("leftmost", "second"),
        ("rightmost", "first"),
        ("front", "second"),
        ("back", "first"),
        ("frontmost", "second"),
        ("backmost", "first"),
    ],
)
def test_target_resolver_axis_selection_returns_unique_instance(
    selector, expected
):
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        ObjectQuery,
        TargetQuery,
        resolve_target,
    )

    candidates = [
        _candidate("first", (2.0, 3.0, 0.0)),
        _candidate("second", (4.0, 5.0, 0.0)),
    ]
    query = TargetQuery(
        object=ObjectQuery(category="banana", selector=selector)
    )
    assert resolve_target(query, candidates) == TargetRef(
        f"objects/{expected}"
    )


@pytest.mark.parametrize("selector", ["left", "right", "front", "back"])
def test_target_resolver_three_candidates_plain_direction_raises_ambiguity(
    selector,
):
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        ObjectQuery,
        TargetQuery,
        resolve_target,
    )

    candidates = [
        _candidate(str(index), (index, index, 0.0)) for index in range(3)
    ]
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_target(
            TargetQuery(object=ObjectQuery(selector=selector)), candidates
        )


@pytest.mark.parametrize("offset", [0.0, 0.000001])
def test_target_resolver_tied_extreme_raises_ambiguity(offset):
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        ObjectQuery,
        TargetQuery,
        resolve_target,
    )

    candidates = [
        _candidate("first", (0.0, 4.0, 0.0)),
        _candidate("second", (0.0, 4.0 + offset, 0.0)),
    ]
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_target(
            TargetQuery(object=ObjectQuery(selector="leftmost")), candidates
        )


def test_target_resolver_nearest_uses_three_dimensional_distance():
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        ObjectQuery,
        TargetQuery,
        resolve_target,
    )

    candidates = [
        _candidate("near_xy", (0.0, 0.0, 5.0)),
        _candidate("near_3d", (1.0, 1.0, 0.0)),
        _candidate("plate", (0.0, 0.0, 0.0), category="plate"),
    ]
    query = TargetQuery(
        object=ObjectQuery(
            category="banana",
            selector="nearest",
            reference=ObjectQuery(category="plate"),
        )
    )
    assert resolve_target(query, candidates) == TargetRef("objects/near_3d")


@pytest.mark.parametrize(
    ("selector", "expected"),
    [("in_front_of", "front"), ("behind", "back")],
)
def test_target_resolver_relative_relation_returns_unique_candidate(
    selector, expected
):
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        ObjectQuery,
        TargetQuery,
        resolve_target,
    )

    candidates = [
        _candidate("front", (1.0, 0.0, 0.0)),
        _candidate("back", (-1.0, 0.0, 0.0)),
        _candidate("plate", (0.0, 0.0, 0.0), category="plate"),
    ]
    query = TargetQuery(
        object=ObjectQuery(
            category="banana",
            selector=selector,
            reference=ObjectQuery(category="plate"),
        )
    )
    assert resolve_target(query, candidates) == TargetRef(
        f"objects/{expected}"
    )


def test_target_resolver_multiple_relative_matches_raises_ambiguity():
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        ObjectQuery,
        TargetQuery,
        resolve_target,
    )

    candidates = [
        _candidate("one", (1.0, 0.0, 0.0)),
        _candidate("two", (2.0, 0.0, 0.0)),
        _candidate("plate", (0.0, 0.0, 0.0), category="plate"),
    ]
    query = TargetQuery(
        object=ObjectQuery(
            category="banana",
            selector="in_front_of",
            reference=ObjectQuery(category="plate"),
        )
    )
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_target(query, candidates)


def test_target_resolver_explicit_frame_applies_inverse_transform():
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        ObjectQuery,
        TargetQuery,
        resolve_target,
    )

    candidates = [
        _candidate("world_left", (0.0, 1.0, 0.0)),
        _candidate("world_right", (0.0, -1.0, 0.0)),
    ]
    frames = {
        "opposite": (
            (-1.0, 0.0, 0.0, 5.0),
            (0.0, -1.0, 0.0, 2.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    }
    query = TargetQuery(
        object=ObjectQuery(
            category="banana",
            selector="left",
            frame="opposite",
        )
    )
    assert resolve_target(query, candidates, frames=frames) == TargetRef(
        "objects/world_right"
    )


def test_target_resolver_attribute_intersection_returns_matching_instance():
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        ObjectQuery,
        TargetQuery,
        resolve_target,
    )

    candidates = [
        _candidate(
            "red", (0.0, 0.0, 0.0), attributes={"color": frozenset({"red"})}
        ),
        _candidate(
            "yellow",
            (0.0, 1.0, 0.0),
            attributes={"color": frozenset({"yellow"})},
        ),
    ]
    query = TargetQuery(
        object=ObjectQuery(
            category="banana",
            attributes={"color": "yellow"},
        )
    )
    assert resolve_target(query, candidates) == TargetRef("objects/yellow")


@pytest.fixture
def drawer_candidates():
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        TargetCandidate,
    )

    return [
        TargetCandidate(
            target=TargetRef("objects/cabinet"),
            spec_type="usd.articulation",
            category="cabinet",
            center_world=(0.0, 0.0, 0.0),
        ),
        *[
            TargetCandidate(
                target=TargetRef("objects/cabinet", semantic),
                spec_type="usd.articulation",
                category="cabinet",
                center_world=(0.0, 0.0, height),
                part_kind="drawer",
                operations=frozenset({"open", "close"}),
            )
            for semantic, height in [
                ("Upper Drawer", 2.0),
                ("lower_drawer", 1.0),
            ]
        ],
    ]


@pytest.mark.parametrize(
    ("part", "semantic"),
    [
        ({"kind": "drawer", "selector": "top"}, "Upper Drawer"),
        ({"kind": "drawer", "selector": "bottom"}, "lower_drawer"),
        ({"semantic_name": " UPPER-drawer "}, "Upper Drawer"),
    ],
)
def test_target_resolver_part_query_returns_original_semantic_name(
    drawer_candidates, part, semantic
):
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        TargetQuery,
        resolve_target,
    )

    query = TargetQuery.model_validate(
        {
            "object": {"category": "cabinet"},
            "part": part,
            "operation": "open",
        }
    )
    assert resolve_target(query, drawer_candidates) == TargetRef(
        "objects/cabinet", semantic, "open"
    )


@pytest.mark.parametrize("operation", [None, "close"])
def test_target_resolver_previous_reference_uses_current_operation(
    drawer_candidates, operation
):
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        TargetQuery,
        resolve_target,
    )

    query = TargetQuery.model_validate(
        {
            "previous": {"step_id": "open", "role_id": "primary"},
            "operation": operation,
        }
    )
    previous = {
        ("open", "primary"): TargetRef(
            "objects/cabinet",
            "Upper Drawer",
            "open",
        )
    }
    assert resolve_target(query, drawer_candidates, previous=previous) == (
        TargetRef("objects/cabinet", "Upper Drawer", operation)
    )


def test_target_resolver_missing_previous_reference_raises_value_error():
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        TargetQuery,
        resolve_target,
    )

    query = TargetQuery.model_validate(
        {
            "previous": {"step_id": "future", "role_id": "primary"},
        }
    )
    with pytest.raises(ValueError, match="previous"):
        resolve_target(query, [])


@pytest.mark.parametrize(
    "payload",
    [
        {"object": {}, "previous": {"step_id": "a", "role_id": "pick"}},
        {"object": {"selector": "nearest"}},
        {"object": {}, "operation": "open"},
    ],
)
def test_target_resolver_invalid_query_raises_validation_error(payload):
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        TargetQuery,
    )

    with pytest.raises(ValidationError):
        TargetQuery.model_validate(payload)


@pytest.mark.parametrize("frame", ["missing", "singular"])
def test_target_resolver_invalid_frame_raises_value_error(frame):
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        ObjectQuery,
        TargetQuery,
        resolve_target,
    )

    query = TargetQuery(object=ObjectQuery(frame=frame, selector="leftmost"))
    with pytest.raises(ValueError, match="frame"):
        resolve_target(
            query,
            [_candidate("one", (0.0, 0.0, 0.0))],
            frames={"singular": [[0.0] * 4] * 4},
        )


def test_target_resolver_unsupported_part_operation_raises_value_error(
    drawer_candidates,
):
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        TargetQuery,
        resolve_target,
    )

    query = TargetQuery.model_validate(
        {
            "object": {"category": "cabinet"},
            "part": {"kind": "drawer", "selector": "top"},
            "operation": "press",
        }
    )
    with pytest.raises(ValueError, match="operation"):
        resolve_target(query, drawer_candidates)


def test_target_resolver_exact_instance_returns_only_named_target():
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        TargetQuery,
        resolve_target,
    )

    candidates = [
        _candidate("one", (0.0, 0.0, 0.0)),
        _candidate("two", (0.0, 1.0, 0.0)),
    ]
    query = TargetQuery.model_validate(
        {"object": {"scene_name": "objects/two"}}
    )
    assert resolve_target(query, candidates) == TargetRef("objects/two")


@pytest.mark.parametrize(
    "center", [(math.nan, 0.0, 0.0), (0.0, math.inf, 0.0)]
)
def test_target_resolver_nonfinite_geometry_raises_value_error(center):
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        TargetQuery,
        resolve_target,
    )

    with pytest.raises(ValueError, match="geometry"):
        resolve_target(
            TargetQuery.model_validate({"object": {}}),
            [_candidate("one", center)],
        )


def test_target_resolver_nearest_tied_distances_raises_ambiguity():
    from robo_orchard_sim.benchmark.composite.target_resolver import (
        TargetQuery,
        resolve_target,
    )

    candidates = [
        _candidate("one", (1.0, 0.0, 0.0)),
        _candidate("two", (-1.0, 0.0, 0.0)),
        _candidate("plate", (0.0, 0.0, 0.0), category="plate"),
    ]
    query = TargetQuery.model_validate(
        {
            "object": {
                "category": "banana",
                "selector": "nearest",
                "reference": {"category": "plate"},
            }
        }
    )
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_target(query, candidates)


def test_target_resolver_unknown_part_type_evidence_raises_value_error(
    drawer_candidates,
):
    from dataclasses import replace

    from robo_orchard_sim.benchmark.composite.target_resolver import (
        TargetQuery,
        resolve_target,
    )

    candidates = [
        replace(candidate, part_kind=None) for candidate in drawer_candidates
    ]
    query = TargetQuery.model_validate(
        {
            "object": {"category": "cabinet"},
            "part": {"kind": "drawer", "selector": "top"},
        }
    )
    with pytest.raises(ValueError, match="No valid"):
        resolve_target(query, candidates)
