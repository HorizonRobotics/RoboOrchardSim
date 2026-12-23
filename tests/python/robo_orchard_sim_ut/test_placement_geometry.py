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

"""Placement geometry against selected drawer bodies and thin trays."""

from types import SimpleNamespace

import pytest
import torch
from pxr import Usd, UsdGeom, UsdPhysics

from robo_orchard_sim.task_components.validators.checkers import (
    PlacementGeometryChecker,
)
from robo_orchard_sim.task_components.validators.physical_entity import (
    SceneBodyKey,
    resolve_bound_placement_body,
)
from robo_orchard_sim.task_components.validators.role_scope import RoleScope


@pytest.fixture
def multi_region_placement(banana_drawer_task_assets):
    from robo_orchard_sim.asset_manager.metadata import (
        JointOperationMeta,
        PlacementRegionMeta,
    )

    env = placement_env(
        (0, 0, 0.06), (0.1,) * 3, (1, 0, 0, 0), (0, 0, 0), False
    )
    assets = banana_drawer_task_assets.with_default_namespace("objects")
    spec = assets.by_role("place")[0]
    spec.placement_regions = tuple(
        PlacementRegionMeta(
            name=name,
            anchor_link="lower",
            local_bounds={
                "min": [-0.1, -0.1, height],
                "max": [0.1, 0.1, height + 0.1],
            },
        )
        for name, height in (("lower", 0.01), ("upper", 0.41))
    )
    spec.joint_operations = tuple(
        JointOperationMeta(
            joint_name=semantic.replace(" ", "_") + "_joint",
            semantic_name=semantic,
            outcome_link="upper",
            operations={
                "open": {
                    "initial_joint_position": 0,
                    "target_joint_fraction": 1,
                    "interaction_link": "upper",
                    "placement_regions": names,
                }
            },
        )
        for semantic, names in (
            ("door", ["lower", "upper"]),
            ("lower drawer", ["lower"]),
        )
    )
    receiver = env.scene.pop("drawer")
    receiver.cfg = spec
    env.scene[spec.scene_name] = receiver
    subject = assets.by_role("pick")[0].scene_name
    env.scene[subject] = env.scene.pop("object")
    return assets, env


def placement_env(position, size, rotation, offset, thin):
    stage = Usd.Stage.CreateInMemory()

    def body(path, dimensions, translation=(0, 0, 0)):
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        cube = UsdGeom.Cube.Define(stage, path + "/collision")
        cube.CreateSizeAttr(1)
        cube.AddTranslateOp().Set(translation)
        cube.AddScaleOp().Set(dimensions)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    body("/World/Object", size, offset)
    for name in ("lower", "upper"):
        path = f"/World/Drawer/{name}"
        body(path, (0.6, 0.4, 0.004 if thin else 0.02))
        if not thin:
            wall = UsdGeom.Cube.Define(stage, path + "/wall")
            wall.CreateSizeAttr(1)
            wall.AddTranslateOp().Set((0.0, 0.19, 0.1))
            wall.AddScaleOp().Set((0.6, 0.02, 0.2))
            UsdPhysics.CollisionAPI.Apply(wall.GetPrim())
    source = SimpleNamespace(
        cfg=SimpleNamespace(prim_path="/World/Object"),
        data=SimpleNamespace(
            root_pos_w=torch.tensor([position], dtype=torch.float32),
            root_quat_w=torch.tensor([rotation], dtype=torch.float32),
        ),
    )
    receiver = SimpleNamespace(
        find_bodies=lambda name: ([{"lower": 0, "upper": 1}[name]], [name]),
        root_physx_view=SimpleNamespace(
            link_paths=[["/World/Drawer/lower", "/World/Drawer/upper"]]
        ),
        data=SimpleNamespace(
            body_pos_w=torch.tensor([[[0, 0, 0], [0, 0, 0.4]]]),
            body_quat_w=torch.tensor([[[1.0, 0, 0, 0]] * 2]),
        ),
    )
    return SimpleNamespace(
        sim=SimpleNamespace(stage=stage),
        scene={"object": source, "drawer": receiver},
    )


@pytest.mark.parametrize(
    "position,size,rotation,offset,thin,expected",
    [
        ((0, 0, 0.06), (0.1,) * 3, (1, 0, 0, 0), (0, 0, 0), False, True),
        ((0.4, 0, 0.06), (0.1,) * 3, (1, 0, 0, 0), (0, 0, 0), False, False),
        ((0, 0, 0.46), (0.1,) * 3, (1, 0, 0, 0), (0, 0, 0), False, False),
        ((0, 0, -0.1), (0.1,) * 3, (1, 0, 0, 0), (0, 0, 0), False, False),
        ((0.29, 0, 0.06), (0.1,) * 3, (1, 0, 0, 0), (0, 0, 0), False, True),
        ((0, 0, 0.41), (0.1, 0.1, 0.8), (1, 0, 0, 0), (0, 0, 0), True, True),
        ((0, 0, 0.1), (0.1,) * 3, (1, 0, 0, 0), (0, 0, 0), True, False),
        ((0.6, 0, 0.06), (0.1,) * 3, (1, 0, 0, 0), (-0.6, 0, 0), True, True),
        (
            (0, 0, 0.06),
            (0.1, 0.1, 0.8),
            (2**-0.5, 2**-0.5, 0, 0),
            (0, 0, 0),
            True,
            True,
        ),
    ],
    ids=[
        "inside",
        "outside_xy",
        "wrong_layer",
        "below",
        "protruding",
        "tall_on_tray",
        "hovering",
        "offset_origin",
        "lying_on_tray",
    ],
)
def test_placement_geometry_object_pose_returns_selected_part_relation(
    position, size, rotation, offset, thin, expected
):
    env = placement_env(position, size, rotation, offset, thin)
    lower = SceneBodyKey("drawer", "lower")
    upper = SceneBodyKey("drawer", "upper")
    scope = RoleScope.from_role_members(
        {"pick": ("object",), "place": (lower, upper)}
    )
    result = PlacementGeometryChecker("pick", "place").evaluate(
        env, None, scope
    )
    assert result.binary["placement_geometry"][("object", lower)] == expected
    if offset != (0, 0, 0):
        assert result.binary["within_xy"][("object", lower)]
    if position == (0, 0, 0.46):
        assert result.binary["placement_geometry"][("object", upper)]


@pytest.mark.parametrize(
    "ceiling,bottom,expected",
    [
        (0.1, 0.05, True),
        (0.1, 0.101, True),
        (0.1, 0.1135, False),
        (0.1, 0.12, False),
        (0.0, 0.001, True),
        (0.0, -0.001, True),
        (0.0, 0.003, False),
        (0.0, -0.003, True),
        (0.0, -0.021, False),
    ],
)
def test_placement_region_height_rejects_other_layers_and_plane_offsets(
    ceiling, bottom, expected
):
    from robo_orchard_sim.asset_manager.metadata import PlacementRegionMeta

    env = placement_env(
        (0, 0, bottom + 0.05),
        (0.1,) * 3,
        (1, 0, 0, 0),
        (0, 0, 0),
        False,
    )
    env.scene["drawer"].cfg = SimpleNamespace(
        placement_regions=(
            PlacementRegionMeta(
                name="region",
                anchor_link="lower",
                local_bounds={
                    "min": [-0.1, -0.1, 0.0],
                    "max": [0.1, 0.1, ceiling],
                },
            ),
        )
    )
    target = SceneBodyKey("drawer", "lower", "region")
    scope = RoleScope.from_role_members(
        {"pick": ("object",), "place": (target,)}
    )
    result = PlacementGeometryChecker("pick", "place").evaluate(
        env, None, scope
    )
    assert result.binary["placement_geometry"][("object", target)] is expected


def test_articulated_placement_completion_requires_stable_released_geometry(
    banana_drawer_task_assets, generated_drawer_env
):
    from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
        PlaceA2BTask,
        PlaceA2BTaskParams,
    )
    from robo_orchard_sim.task_components.role_registry import (
        RoleRegistry,
        TargetRef,
    )
    from robo_orchard_sim.task_components.validators.context import (
        ValidatorContext,
        ValidatorRobotContext,
    )
    from robo_orchard_sim.task_components.validators.metrics import (
        SceneMetrics,
    )

    env, _ = generated_drawer_env
    bindings = {
        "pick": TargetRef("objects/banana"),
        "place": TargetRef("objects/drawer", "upper drawer"),
    }
    task = PlaceA2BTask(
        assets=banana_drawer_task_assets,
        params=PlaceA2BTaskParams(placement_dwell_steps=2),
        role_bindings=bindings,
    )
    registry = RoleRegistry()
    for role, target in bindings.items():
        registry.bind_one(0, role, target)
    validator = task.build_validator(
        context=ValidatorContext(
            robot=ValidatorRobotContext(robot_name="robot"),
            role_registry=registry,
        )
    )
    receiver = task.get_role_scene_entities("place")[0]
    criterion = validator.criteria[-1][0]
    results = []
    for geometry, contacted in (
        (False, False),
        (True, True),
        (True, False),
        (True, True),
        (True, False),
        (True, False),
    ):
        validator.metric_store.update(
            SceneMetrics(
                unary={
                    "contacted": {"objects/banana": contacted},
                    "stationary": {"objects/banana": False},
                },
                binary={
                    "within_xy": {("objects/banana", receiver): True},
                    "placement_geometry": {
                        ("objects/banana", receiver): geometry
                    },
                },
                global_values={"gripper_open": False},
            )
        )
        results.append(criterion(env))
    assert results == [False, False, False, False, False, True]


@pytest.mark.parametrize(
    "position,expected",
    [((0, 0, 0.06), True), ((0.2, 0, 0.06), False), ((0, 0, 0.46), False)],
    ids=["on_tray", "outside_region_inside_body", "wrong_layer"],
)
def test_placement_region_door_operation_uses_tray_bounds(position, expected):
    from robo_orchard_sim.asset_manager.metadata import (
        JointOperationMeta,
        PlacementRegionMeta,
    )
    from robo_orchard_sim.task_components.role_registry import TargetRef

    env = placement_env(position, (0.1,) * 3, (1, 0, 0, 0), (0, 0, 0), False)
    region = PlacementRegionMeta(
        name="tray",
        anchor_link="lower",
        local_bounds={"min": [-0.1, -0.1, 0.01], "max": [0.1, 0.1, 0.01]},
    )
    env.scene["drawer"].cfg = SimpleNamespace(
        placement_regions=(region,),
        joint_operations=(
            JointOperationMeta(
                joint_name="door_joint",
                semantic_name="door",
                outcome_link="upper",
                operations={
                    "open": {
                        "initial_joint_position": 0,
                        "target_joint_fraction": 1,
                        "interaction_link": "upper",
                        "placement_regions": ["tray"],
                    }
                },
            ),
        ),
    )
    key = resolve_bound_placement_body(
        env, TargetRef("drawer", "door", "open")
    )
    scope = RoleScope.from_role_members({"pick": ("object",), "place": (key,)})
    result = PlacementGeometryChecker("pick", "place").evaluate(
        env, None, scope
    )
    assert (key, result.binary["placement_geometry"][("object", key)]) == (
        SceneBodyKey("drawer", "lower", "tray"),
        expected,
    )


@pytest.mark.parametrize("selected", [None, "lower", "missing"])
def test_placement_region_multiple_compartments_requires_valid_selection(
    selected,
):
    from robo_orchard_sim.asset_manager.metadata import PlacementRegionMeta
    from robo_orchard_sim.task_components.role_registry import TargetRef
    from robo_orchard_sim.task_components.validators.physical_entity import (
        placement_body_key,
    )

    regions = tuple(
        PlacementRegionMeta(
            name=name,
            anchor_link="base",
            local_bounds={
                "min": [-0.1, -0.1, height],
                "max": [0.1, 0.1, height],
            },
        )
        for name, height in (("lower", 0), ("upper", 0.3))
    )
    asset = SimpleNamespace(placement_regions=regions)
    target = TargetRef("fridge", placement_region=selected)
    if selected == "lower":
        assert placement_body_key(asset, target) == SceneBodyKey(
            "fridge", "base", "lower"
        )
    else:
        with pytest.raises(ValueError):
            placement_body_key(asset, target)


@pytest.mark.parametrize(
    "semantic,selected,position,expected",
    [
        (None, None, (0, 0, 0.06), True),
        (None, None, (0, 0, 0.46), True),
        (None, None, (0, 0, 0.26), False),
        (None, None, (0.2, 0, 0.06), False),
        ("door", None, (0, 0, 0.46), True),
        ("door", "lower", (0, 0, 0.46), False),
        (None, "upper", (0, 0, 0.06), False),
        ("lower drawer", None, (0, 0, 0.46), False),
    ],
)
def test_articulated_placement_region_selection_accepts_only_eligible_geometry(
    multi_region_placement, semantic, selected, position, expected
):
    from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
        PlaceA2BTask,
        PlaceA2BTaskParams,
    )
    from robo_orchard_sim.task_components.role_registry import (
        RoleRegistry,
        TargetRef,
    )
    from robo_orchard_sim.task_components.validators.context import (
        ValidatorContext,
        ValidatorRobotContext,
    )
    from robo_orchard_sim.task_components.validators.metrics import (
        SceneMetrics,
    )

    assets, env = multi_region_placement
    bindings = {
        "pick": TargetRef(assets.by_role("pick")[0].scene_name),
        "place": TargetRef(
            assets.by_role("place")[0].scene_name,
            semantic_name=semantic,
            placement_region=selected,
        ),
    }
    task = PlaceA2BTask(
        assets,
        params=PlaceA2BTaskParams(placement_dwell_steps=1),
        role_bindings=bindings,
    )
    registry = RoleRegistry()
    for role, target in bindings.items():
        registry.bind_one(0, role, target)
    context = ValidatorContext(
        robot=ValidatorRobotContext(robot_name="robot"),
        role_registry=registry,
    )
    validator = task.build_validator(context)
    subject = bindings["pick"].scene_name
    env.scene[subject].data.root_pos_w[0] = torch.tensor(position)
    geometry = PlacementGeometryChecker("pick", "place").evaluate(
        env, context, validator.metric_store.scope
    )
    validator.metric_store.update(
        SceneMetrics(
            unary={"stationary": {subject: True}},
            binary=geometry.binary,
            global_values={"gripper_open": True},
        )
    )
    assert validator.criteria[-1][0](env) is expected


def test_articulated_placement_whole_unannotated_receiver_raises_value_error(
    banana_drawer_task_assets,
):
    from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
        PlaceA2BTask,
    )
    from robo_orchard_sim.task_components.role_registry import TargetRef

    assets = banana_drawer_task_assets.with_default_namespace("objects")
    with pytest.raises(ValueError, match="no placement regions"):
        PlaceA2BTask(
            assets,
            role_bindings={
                role: TargetRef(assets.by_role(role)[0].scene_name)
                for role in ("pick", "place")
            },
        )


def test_articulated_placement_unbound_task_exposes_all_receiver_regions(
    multi_region_placement,
):
    from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
        PlaceA2BTask,
    )

    assets, _env = multi_region_placement
    task = PlaceA2BTask(assets)
    assert tuple(task.get_role_scene_entities("place")) == (
        SceneBodyKey("objects/drawer", "lower", "lower"),
        SceneBodyKey("objects/drawer", "lower", "upper"),
    )
