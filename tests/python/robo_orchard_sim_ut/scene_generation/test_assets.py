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

"""Typed Registry construction and actual USD geometry/physics persistence."""

import math
from pathlib import Path

import pytest
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

from robo_orchard_sim.asset_manager.registry.spec_builders import (
    build_articulated_object_spec,
    build_rigid_object_spec,
)
from robo_orchard_sim.scene_generation.runtime.scene_builder import (
    build_scene,
    measure_bounds,
    resolve_assets,
    validate_generated_placement,
)


def test_build_scene_explicit_reserved_region_rejects_output(
    app, asset_registry, tabletop, tmp_path
):
    output = tmp_path / "invalid.usda"
    with pytest.raises(ValueError, match="world X.*0.2"):
        build_scene(
            app,
            asset_registry,
            {
                "objects": [
                    {
                        "name": "cube",
                        "uuid": "rigid",
                        "scale": [2, 3, 1],
                    }
                ],
                "predicates": [
                    {
                        "type": "place-on-base",
                        "object": "cube",
                        "x": 0.3,
                        "y": 0,
                        "yaw": 45,
                    }
                ],
            },
            output,
            scene=tabletop,
            device="cpu",
        )
    assert not output.exists()


def test_validate_generated_placement_tilted_box_rejects_reserved_region():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    cube = UsdGeom.Cube.Define(stage, "/World/Objects/box")
    cube.CreateSizeAttr(1)
    cube.AddTranslateOp().Set(Gf.Vec3d(0.35, 0, 0))
    cube.AddRotateYOp().Set(60)
    cube.AddScaleOp().Set(Gf.Vec3f(0.1, 0.1, 0.4))
    with pytest.raises(ValueError, match="world X.*0.2"):
        validate_generated_placement(stage)


def test_resolve_assets_duplicate_uuid_creates_independent_named_configs(
    asset_registry,
):
    selected = resolve_assets(
        asset_registry,
        [
            {"name": "cube", "uuid": "rigid"},
            {"name": "cube_1", "uuid": "rigid"},
        ],
    )
    assert [item.name for item in selected] == ["cube", "cube_1"]
    assert selected[0].cfg is not selected[1].cfg


def test_resolve_assets_articulation_extra_scale_raises_value_error(
    asset_registry,
):
    with pytest.raises(ValueError, match="articulation scale"):
        resolve_assets(
            asset_registry,
            [{"name": "cabinet", "uuid": "articulated", "scale": [2, 2, 2]}],
        )


def test_resolve_assets_missing_usd_reports_asset_path(asset_registry):
    path = Path(asset_registry.get_meta("rigid").usd_path)
    path.unlink()
    with pytest.raises(FileNotFoundError, match=str(path)):
        resolve_assets(asset_registry, [{"name": "cube", "uuid": "rigid"}])


@pytest.mark.parametrize("bounds_source", ["measured", "configured"])
def test_build_scene_scaled_rigid_reopened_geometry_matches(
    app, asset_registry, tabletop, tmp_path, bounds_source
):
    if bounds_source == "configured":

        def configured_rigid(meta, name, role, config):
            spec = build_rigid_object_spec(meta, name, role, config)
            spec.aabb_min = (-0.02, -0.06, 0.0)
            spec.aabb_max = (0.08, 0.04, 0.1)
            return spec

        asset_registry.register_spec_builder(
            "usd.rigid_object", configured_rigid, replace=True
        )
    output = tmp_path / "nested" / "rigid.usda"
    build_scene(
        app,
        asset_registry,
        {
            "objects": [{"name": "cube", "uuid": "rigid", "scale": [2, 3, 1]}],
            "predicates": [
                {
                    "type": "place-on-base",
                    "object": "cube",
                    "x": 0.5,
                    "y": -0.1,
                    "yaw": 90,
                }
            ],
        },
        output,
        scene=tabletop,
        device="cpu",
    )
    stage = Usd.Stage.Open(str(output))
    box = measure_bounds(stage.GetPrimAtPath("/World/Objects/cube"))
    assert box.dimensions == pytest.approx((0.3, 0.2, 0.1))
    assert box.center == pytest.approx((0.5, -0.1, 0.552))


def test_build_scene_articulation_initial_joint_shape_survives_reopen(
    app, asset_registry, tabletop, tmp_path
):
    output = tmp_path / "articulation.usda"
    build_scene(
        app,
        asset_registry,
        {
            "objects": [{"name": "cabinet", "uuid": "articulated"}],
            "predicates": [
                {
                    "type": "place-on-base",
                    "object": "cabinet",
                    "x": 0.5,
                    "y": 0.0,
                    "yaw": 20,
                }
            ],
        },
        output,
        scene=tabletop,
        device="cpu",
    )
    stage = Usd.Stage.Open(str(output))
    joints = [
        prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)
    ]
    state = PhysxSchema.JointStateAPI(joints[0], "angular")
    assert state.GetPositionAttr().Get() == pytest.approx(math.degrees(0.65))
    bounds = measure_bounds(stage.GetPrimAtPath("/World/Objects/cabinet"))
    assert bounds.lower[2] == pytest.approx(0.502, abs=1e-4)


@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_build_scene_articulation_initial_joint_positions_match_geometry(
    app, asset_registry, tabletop, tmp_path, scale
):
    def configured_articulation(meta, name, role, config):
        spec = build_articulated_object_spec(meta, name, role, config)
        spec.template_cfg.init_state.joint_pos = {"hinge": 0.65}
        spec.template_cfg.spawn.scale = (scale, scale, scale)
        return spec

    asset_registry.register_spec_builder(
        "usd.articulation", configured_articulation, replace=True
    )
    output = tmp_path / "articulation.usda"
    build_scene(
        app,
        asset_registry,
        {
            "objects": [{"name": "cabinet", "uuid": "articulated"}],
            "predicates": [
                {
                    "type": "place-on-base",
                    "object": "cabinet",
                    "x": 0.5,
                    "y": 0.0,
                    "yaw": 0,
                }
            ],
        },
        output,
        scene=tabletop,
        device="cpu",
    )
    stage = Usd.Stage.Open(str(output))
    root = "/World/Objects/cabinet/Asset"
    base = UsdGeom.Xformable(stage.GetPrimAtPath(root + "/base"))
    lid = UsdGeom.Xformable(stage.GetPrimAtPath(root + "/lid"))
    relative = (
        lid.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        * base.ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        ).GetInverse()
    )
    assert tuple(relative.ExtractTranslation()) == pytest.approx(
        (0.1 * math.sin(0.65), 0.0, 0.1 + 0.1 * math.cos(0.65)),
        abs=1e-4,
    )
    box = measure_bounds(stage.GetPrimAtPath("/World/Objects/cabinet"))
    expected_dimensions = (
        0.05 + 0.05 * math.cos(0.65) + 0.15 * math.sin(0.65),
        0.1,
        0.15 + 0.15 * math.cos(0.65) + 0.05 * math.sin(0.65),
    )
    assert box.dimensions == pytest.approx(
        tuple(value * scale for value in expected_dimensions), abs=1e-4
    )


def test_build_scene_rigid_physical_overrides_survive_reopen(
    app, asset_registry, tabletop, tmp_path
):
    output = tmp_path / "physical.usda"
    build_scene(
        app,
        asset_registry,
        {
            "objects": [{"name": "cube", "uuid": "rigid"}],
            "predicates": [],
        },
        output,
        scene=tabletop,
        device="cpu",
    )
    stage = Usd.Stage.Open(str(output))
    body = stage.GetPrimAtPath("/World/Objects/cube/Asset")
    assert UsdPhysics.MassAPI(body).GetMassAttr().Get() == pytest.approx(0.17)
    assert (
        PhysxSchema.PhysxRigidBodyAPI(body).GetDisableGravityAttr().Get()
        is False
    )


def test_build_scene_same_uuid_instances_keep_distinct_poses(
    app, asset_registry, tabletop, tmp_path
):
    output = tmp_path / "instances.usda"
    build_scene(
        app,
        asset_registry,
        {
            "objects": [
                {"name": "cube", "uuid": "rigid"},
                {"name": "cube_1", "uuid": "rigid"},
            ],
            "predicates": [
                {
                    "type": "place-on-base",
                    "object": name,
                    "x": position_x,
                    "y": 0.0,
                    "yaw": 0,
                }
                for name, position_x in [("cube", 0.35), ("cube_1", 0.75)]
            ],
        },
        output,
        scene=tabletop,
        device="cpu",
    )
    stage = Usd.Stage.Open(str(output))
    centers = [
        measure_bounds(stage.GetPrimAtPath("/World/Objects/" + name)).center
        for name in ("cube", "cube_1")
    ]
    for actual, expected in zip(
        centers, [(0.35, 0.0, 0.552), (0.75, 0.0, 0.552)], strict=True
    ):
        assert actual == pytest.approx(expected)


def test_build_scene_internal_usd_transforms_use_effective_geometry(
    app, asset_registry, tabletop, tmp_path
):
    source = Usd.Stage.Open(asset_registry.get_meta("rigid").usd_path)
    UsdGeom.SetStageMetersPerUnit(source, 0.01)
    UsdGeom.Xformable(source.GetPrimAtPath("/Root/geometry")).AddScaleOp().Set(
        Gf.Vec3f(2, 3, 1)
    )
    source.GetRootLayer().Save()
    output = tmp_path / "internal.usda"
    build_scene(
        app,
        asset_registry,
        {
            "objects": [{"name": "cube", "uuid": "rigid", "scale": [2, 3, 1]}],
            "predicates": [
                {
                    "type": "place-on-base",
                    "object": "cube",
                    "x": 0.5,
                    "y": 0.0,
                    "yaw": 0,
                }
            ],
        },
        output,
        scene=tabletop,
        device="cpu",
    )
    stage = Usd.Stage.Open(str(output))
    box = measure_bounds(stage.GetPrimAtPath("/World/Objects/cube"))
    assert box.dimensions == pytest.approx((0.4, 0.9, 0.1))
    assert box.lower[2] == pytest.approx(0.502)


def test_build_scene_existing_file_refuses_overwrite(
    app, asset_registry, tabletop, tmp_path
):
    output = tmp_path / "existing.usda"
    output.write_text("user data")
    with pytest.raises(FileExistsError):
        build_scene(
            app,
            asset_registry,
            {"objects": [], "predicates": []},
            output,
            scene=tabletop,
            device="cpu",
        )
    assert output.read_text() == "user data"
