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

"""Robot-free load, settle, state persistence and failure reporting."""

import math

import pytest
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

from robo_orchard_sim.scene_generation.runtime.runner import (
    SceneRunError,
    run_scene,
)
from robo_orchard_sim.scene_generation.runtime.scene_builder import (
    build_scene,
    measure_bounds,
    simulation_stage,
)
from robo_orchard_sim.scene_generation.runtime.settling import (
    run_physics,
    settle_scene,
    validate_scene,
)


def fixed_request(uuid="rigid", name="cube"):
    return {
        "objects": [{"name": name, "uuid": uuid}],
        "predicates": [
            {
                "type": "place-on-base",
                "object": name,
                "x": 0.5,
                "y": 0.0,
                "yaw": 35.0,
            }
        ],
    }


def test_run_scene_external_app_second_run_creates_independent_scene(
    app, asset_registry, tabletop, tmp_path
):
    outputs = []
    for index in range(2):
        name = f"cube_{index}"
        output = tmp_path / f"final_{index}.usda"
        run_scene(
            app,
            asset_registry,
            fixed_request(name=name),
            output,
            work_dir=tmp_path / f"work_{index}",
            num_steps=1,
            device="cpu",
            scene=tabletop,
        )
        stage = Usd.Stage.Open(str(output))
        names = {
            prim.GetName()
            for prim in stage.GetPrimAtPath("/World/Objects").GetChildren()
        }
        outputs.append(names)
    assert outputs == [{"cube_0"}, {"cube_1"}]


@pytest.mark.parametrize("destination", ["usd", "png"])
def test_run_scene_output_created_during_capture_preserves_other_writer(
    app, asset_registry, tabletop, tmp_path, monkeypatch, destination
):
    from robo_orchard_sim.ext.sim.viewports import ViewportCamera

    output = tmp_path / "final.usda"
    screenshot = tmp_path / "view.png"
    target = output if destination == "usd" else screenshot
    capture = ViewportCamera.capture_viewport_to_buffer

    def capture_after_competing_write(camera, callback, **capture_options):
        target.write_bytes(b"other writer")
        return capture(camera, callback, **capture_options)

    monkeypatch.setattr(
        ViewportCamera,
        "capture_viewport_to_buffer",
        capture_after_competing_write,
    )
    with pytest.raises(SceneRunError) as failure:
        run_scene(
            app,
            asset_registry,
            fixed_request(),
            output,
            work_dir=tmp_path / "work",
            screenshot=screenshot,
            num_steps=1,
            device="cpu",
            scene=tabletop,
        )
    assert failure.value.phase == "settle_and_capture"
    assert target.read_bytes() == b"other writer"


def test_run_scene_capture_failure_retains_solved_source_and_phase(
    app, asset_registry, tabletop, tmp_path, monkeypatch
):
    from robo_orchard_sim.ext.sim.viewports import ViewportCamera

    def fail_capture(camera, callback, **capture_options):
        raise RuntimeError("injected viewport failure")

    monkeypatch.setattr(
        ViewportCamera, "capture_viewport_to_buffer", fail_capture
    )
    work_dir = tmp_path / "work"
    with pytest.raises(SceneRunError) as failure:
        run_scene(
            app,
            asset_registry,
            fixed_request(),
            tmp_path / "final.usda",
            work_dir=work_dir,
            screenshot=tmp_path / "view.png",
            num_steps=1,
            device="cpu",
            scene=tabletop,
        )
    error = failure.value
    assert (
        error.phase,
        error.work_dir,
        (work_dir / "solved.usda").is_file(),
    ) == ("settle_and_capture", work_dir, True)
    assert set(error.timings_seconds) == {"generate", "settle_and_capture"}


def test_simulation_stage_reopen_uses_physics_rate_not_render_rate(
    app, tmp_path
):
    source = tmp_path / "clock.usda"
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(24.0)
    physics = UsdPhysics.Scene.Define(stage, "/physicsScene")
    PhysxSchema.PhysxSceneAPI.Apply(
        physics.GetPrim()
    ).CreateTimeStepsPerSecondAttr(120)
    stage.GetRootLayer().Save()
    with simulation_stage(app, scene_path=source, device="cpu") as (
        _,
        simulation,
        _scene,
    ):
        assert simulation.get_physics_dt() == pytest.approx(1.0 / 120)


def test_settle_scene_rigid_saved_pose_reopens_on_table(
    app, asset_registry, tabletop, tmp_path
):
    source, output = tmp_path / "source.usda", tmp_path / "settled.usda"
    build_scene(
        app,
        asset_registry,
        {
            "objects": [{"name": "cube", "uuid": "rigid"}],
            "predicates": [
                {
                    "type": "place-on-base",
                    "object": "cube",
                    "x": 0.5,
                    "y": 0,
                    "yaw": 35,
                }
            ],
        },
        source,
        scene=tabletop,
        device="cpu",
    )
    settle_scene(app, source, output, num_steps=60, device="cpu")
    stage = Usd.Stage.Open(str(output))
    bounds = measure_bounds(stage.GetPrimAtPath("/World/Objects/cube"))
    assert bounds.lower[2] == pytest.approx(0.5, abs=0.005)
    assert UsdPhysics.MassAPI(
        stage.GetPrimAtPath("/World/Objects/cube/Asset")
    ).GetMassAttr().Get() == pytest.approx(0.17)


def test_settle_scene_articulation_saves_changed_joint_without_locking(
    app, asset_registry, tabletop, tmp_path
):
    source, output = tmp_path / "source.usda", tmp_path / "settled.usda"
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
                    "y": 0,
                    "yaw": 0,
                }
            ],
        },
        source,
        scene=tabletop,
        device="cpu",
    )
    settle_scene(app, source, output, num_steps=30, device="cpu")
    stage = Usd.Stage.Open(str(output))
    joint = next(
        prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)
    )
    value = PhysxSchema.JointStateAPI(joint, "angular").GetPositionAttr().Get()
    assert abs(value - math.degrees(0.65)) > 0.1
    schema = UsdPhysics.RevoluteJoint(joint)
    assert (
        schema.GetLowerLimitAttr().Get(),
        schema.GetUpperLimitAttr().Get(),
    ) == (-90, 90)


def test_validate_scene_no_dynamic_objects_reports_not_executed(app, tmp_path):
    source = tmp_path / "empty.usda"
    stage = Usd.Stage.CreateNew(str(source))
    stage.GetRootLayer().Save()
    success, diagnostics = validate_scene(
        app, source, num_steps=1, device="cpu"
    )
    assert not success
    assert "error" in diagnostics


def test_settle_scene_saved_articulation_reloads_same_links_and_joints(
    app, asset_registry, tabletop, tmp_path
):
    source, output = tmp_path / "source.usda", tmp_path / "settled.usda"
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
                    "y": -0.1,
                    "yaw": 35,
                }
            ],
        },
        source,
        scene=tabletop,
        device="cpu",
    )
    settle_scene(app, source, output, num_steps=60, device="cpu")
    stage = Usd.Stage.Open(str(output))
    initial, _ = run_physics(app, output, 1, device="cpu")
    for bodies, joints in initial:
        for path, pose in bodies:
            transform = UsdGeom.Xformable(
                stage.GetPrimAtPath(path)
            ).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            assert tuple(transform.ExtractTranslation()) == pytest.approx(
                pose[:3], abs=1e-4
            )
        for path, angular, position in joints:
            state = PhysxSchema.JointStateAPI(
                stage.GetPrimAtPath(path), "angular" if angular else "linear"
            )
            expected = math.degrees(position) if angular else position
            assert state.GetPositionAttr().Get() == pytest.approx(
                expected, abs=1e-3
            )


def test_settle_scene_articulation_existing_drive_survives_reopen(
    app, asset_registry, tabletop, tmp_path
):
    source_asset = Usd.Stage.Open(
        asset_registry.get_meta("articulated").usd_path
    )
    drive = UsdPhysics.DriveAPI.Apply(
        source_asset.GetPrimAtPath("/Root/hinge"), "angular"
    )
    drive.CreateStiffnessAttr(0.2)
    drive.CreateDampingAttr(0.01)
    drive.CreateTargetPositionAttr(30.0)
    source_asset.GetRootLayer().Save()
    source, output = tmp_path / "source.usda", tmp_path / "settled.usda"
    build_scene(
        app,
        asset_registry,
        {
            "objects": [{"name": "cabinet", "uuid": "articulated"}],
            "predicates": [],
        },
        source,
        scene=tabletop,
        device="cpu",
    )
    settle_scene(app, source, output, num_steps=5, device="cpu")
    stage = Usd.Stage.Open(str(output))
    drive = UsdPhysics.DriveAPI(
        stage.GetPrimAtPath("/World/Objects/cabinet/Asset/hinge"), "angular"
    )
    assert (
        drive.GetStiffnessAttr().Get(),
        drive.GetDampingAttr().Get(),
        drive.GetTargetPositionAttr().Get(),
    ) == pytest.approx((0.2, 0.01, 30.0))


def test_settle_scene_articulation_fixed_root_keeps_placed_position(
    app, asset_registry, tabletop, tmp_path
):
    source = tmp_path / "source.usda"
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
                    "y": -0.1,
                    "yaw": 35,
                }
            ],
        },
        source,
        scene=tabletop,
        device="cpu",
    )
    stage = Usd.Stage.Open(str(source))
    path = "/World/Objects/cabinet/Asset/base"
    expected = (
        UsdGeom.Xformable(stage.GetPrimAtPath(path))
        .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        .ExtractTranslation()
    )
    _, final = run_physics(app, source, 60, device="cpu")
    poses = {path: pose for bodies, _ in final for path, pose in bodies}
    assert poses[path][:3] == pytest.approx(tuple(expected), abs=1e-4)
