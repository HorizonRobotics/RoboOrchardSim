# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.

import math

import pytest

from robo_orchard_sim.task_generation.native_queries import (
    resolve_native_params,
)


def rigid(name, category, center, size=0.1, **extra):
    return {
        "scene_name": name,
        "category": category,
        "spec_type": "usd.rigid_object",
        "attributes": {},
        "tags": ["has_interactive_poses"],
        "center_world": center,
        "bounds_world": [
            [value + offset for value in center]
            for offset in (-size / 2, size / 2)
        ],
        **extra,
    }


@pytest.fixture
def objects():
    return [
        rigid("tray", "tray", (0, 0, 0), tags=["is_container"]),
        rigid("bowl", "bowl", (2, 0, 0), tags=["is_container"]),
        rigid("red", "cup", (0.4, 0.02, 0), attributes={"color": ["red"]}),
        rigid("blue", "cup", (1, -0.2, 0)),
    ]


def pick(objects, query):
    params = {"instruction": "Pick it up.", "role_queries": {"pick": query}}
    result = resolve_native_params("pick_category", params, objects)
    return result["role_bindings"]["pick"]["scene_name"]


@pytest.mark.parametrize(
    "query",
    [
        {"attributes": {"color": "red"}},
        {
            "selector": "between",
            "reference": {"category": "tray"},
            "second_reference": {"category": "bowl"},
        },
    ],
)
def test_pick_unique_query_selects_matching_object(objects, query):
    assert pick(objects, query) == "red"


def test_pick_small_volume_difference_selects_smaller_bead():
    beads = [
        rigid("large", "bead", (1, 0, 0), size=0.006),
        rigid("small", "bead", (0, 0, 0), size=0.005),
    ]
    assert pick(beads, {"selector": "smallest", "metric": "volume"}) == "small"


@pytest.mark.parametrize(
    ("query", "message"),
    [
        ({"category": "cup"}, "Ambiguous"),
        ({"category": "cup", "many": True}, "requires one object"),
    ],
)
def test_pick_non_unique_query_rejects_binding(objects, query, message):
    with pytest.raises(ValueError, match=message):
        pick(objects, query)


def test_pick_supplied_role_bindings_rejects_candidate(objects):
    params = {
        "instruction": "Pick the blue cup.",
        "role_queries": {"pick": {"scene_name": "blue"}},
        "role_bindings": {"pick": {"scene_name": "red"}},
    }
    with pytest.raises(ValueError, match="role_bindings"):
        resolve_native_params("pick_category", params, objects)


@pytest.mark.parametrize(
    "query",
    [
        {"selector": "nearest", "reference": {"category": "tray"}},
        {"selector": "leftmost"},
    ],
)
def test_place_ineligible_candidates_excluded_before_ranking(objects, query):
    tags = ["is_container", "has_interactive_poses"]
    objects[0] = rigid("tray", "tray", (0, 1, 0), tags=tags)
    objects.append(rigid("other", "cup", (0, 0.9, 0), tags=[]))
    params = {
        "instruction": "Place the item on the tray.",
        "role_queries": {"pick": query, "place": {"category": "tray"}},
    }
    result = resolve_native_params("place_a2b", params, objects)
    assert result["role_bindings"] == {
        "pick": {"scene_name": "red"},
        "place": {"scene_name": "tray"},
    }


def test_sorting_collection_query_preserves_all_pairs(objects):
    params = {
        "instruction": "Put every cup on the tray.",
        "placements": [
            {
                "item": {"category": "cup", "many": True},
                "receiver": {"category": "tray"},
            }
        ],
    }
    result = resolve_native_params("sorting", params, objects)
    assert sorted(result["placements"], key=lambda pair: pair["item"]) == [
        {"item": "blue", "receiver": "tray"},
        {"item": "red", "receiver": "tray"},
    ]


@pytest.mark.parametrize("kind", ["sorting", "exclusion"])
def test_placement_collection_matching_receiver_omits_self_pair(kind, objects):
    objects.append(rigid("other_tray", "tray", (1, 0, 0)))
    params = {
        "instruction": "Put the other trays on the main tray.",
        "placements": [
            {
                "item": {"category": "tray", "many": True},
                "receiver": {"scene_name": "tray"},
            }
        ],
    }
    if kind == "exclusion":
        params["exclude"] = {"objects": [{"scene_name": "red"}]}
    result = resolve_native_params(kind, params, objects)
    assert result["placements"] == [{"item": "other_tray", "receiver": "tray"}]


@pytest.fixture
def hinge():
    return {
        "semantic_name": "door",
        "joint_name": "hinge",
        "joint_kind": "angular",
        "joint_limits": [-math.radians(95), 0],
        "position": -1.4,
        "operation_metadata": {
            "open": {
                "initial_joint_position": 0,
                "target_joint_fraction": 0.4,
            },
            "close": {"target_joint_fraction": 1},
        },
    }


def cabinet(part):
    return {
        "scene_name": "cabinet",
        "category": "cabinet",
        "spec_type": "usd.articulation",
        "parts": [part],
    }


def joint_goal_range(part, bounds, objects):
    params = {
        "instruction": "Move the door without lifting the red cup.",
        "joint_goals": [
            {
                "object": {"category": "cabinet"},
                "semantic_name": "door",
                "position_range": bounds,
            }
        ],
        "exclude": {"objects": [{"scene_name": "red"}]},
    }
    result = resolve_native_params(
        "exclusion", params, [*objects, cabinet(part)]
    )
    return result["joint_goals"][0]["position_range"]


@pytest.mark.parametrize("bounds", [[-3.0, -2.0], [0.1, 0.2]])
def test_explicit_joint_goal_disjoint_from_limits_rejects_query(
    hinge, bounds, objects
):
    with pytest.raises(
        ValueError, match="outside joint limits.*cabinet/hinge"
    ):
        joint_goal_range(hinge, bounds, objects)


@pytest.mark.parametrize("bounds", [[-2.0, -1.0], [0.0, 0.1]])
def test_explicit_joint_goal_overlapping_limits_preserves_interval(
    hinge, bounds, objects
):
    assert joint_goal_range(hinge, bounds, objects) == bounds


def excluded_range(part, state):
    pair = {"item": {"category": "cup"}, "receiver": {"category": "tray"}}
    joint = {"object": {"category": "cabinet"}, "semantic_name": "door"}
    params = {
        "instruction": f"Place the cup on the tray. Keep the door {state}.",
        "placements": [pair],
        "exclude": {"joints": [{**joint, "state": state}]},
    }
    instances = [
        cabinet(part),
        rigid("cup", "cup", (1, 1, 1)),
        rigid("tray", "tray", (0, 0, 0), tags=["is_container"]),
    ]
    result = resolve_native_params("exclusion", params, instances)
    return result["exclude"]["joints"][0]["position_range"]


def test_joint_reversed_hinge_uses_negative_radians(hinge):
    assert excluded_range(hinge, "open") == pytest.approx(
        [-math.radians(95), -math.radians(57)]
    )


def test_joint_offset_slide_uses_available_travel(hinge):
    slide = {
        **hinge,
        "joint_name": "slide",
        "joint_kind": "linear",
        "joint_limits": [0.1, 0.3],
        "position": 0.25,
        "operation_metadata": {
            "open": {
                "initial_joint_position": 0.1,
                "target_joint_fraction": 0.6,
            },
            "close": {"target_joint_fraction": 0.05},
        },
    }
    assert excluded_range(slide, "open") == pytest.approx([0.22, 0.305])


def test_joint_missing_limits_rejects_state_query(hinge):
    del hinge["joint_limits"]
    with pytest.raises(ValueError, match="Missing joint limits"):
        excluded_range(hinge, "open")


def test_joint_conflicting_close_target_rejects_state_query(hinge):
    hinge["operation_metadata"]["close"]["target_joint_fraction"] = 0.2
    with pytest.raises(ValueError, match="Conflicting open/close"):
        excluded_range(hinge, "closed")


@pytest.mark.parametrize("position", [None, 0.09])
def test_excluded_joint_invalid_initial_state_rejects_query(hinge, position):
    if position is None:
        del hinge["position"]
    else:
        hinge["position"] = position
    with pytest.raises(ValueError, match="initial position.*hinge"):
        excluded_range(hinge, "closed")


def test_excluded_joint_initial_position_on_boundary_accepts_query(hinge):
    hinge["position"] = -0.0873
    assert excluded_range(hinge, "closed") == [-0.0873, 0.0873]


def test_excluded_hinge_at_fully_open_stop_preserves_endpoint(hinge):
    opened = math.radians(90)
    hinge.update(
        joint_limits=[0.0, opened],
        position=opened,
        operation_metadata={
            "open": {
                "initial_joint_position": 0.0,
                "target_joint_fraction": 0.4,
            },
            "close": {"target_joint_fraction": 0.0},
        },
    )
    assert excluded_range(hinge, "open")[1] == opened
