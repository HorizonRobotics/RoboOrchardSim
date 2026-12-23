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

"""Public settling file safety with simulator/renderer boundary substitutes."""

from __future__ import annotations
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from robo_orchard_sim.asset_manager.registry.types import (
    ARTICULATION_SPEC_TYPE,
)
from robo_orchard_sim.scene_generation.runtime import scene_builder
from robo_orchard_sim.scene_generation.runtime.settling import (
    capture_screenshot,
    run_physics,
)


@pytest.fixture
def simulator_boundary(monkeypatch):
    boundary = SimpleNamespace(allow=False, on_stop=None, object_lower_x=0.4)
    physics = SimpleNamespace(
        IsA=lambda schema: schema == "physics-scene",
        GetCustomDataByKey=lambda key: None,
        GetPath=lambda: "/World/Physics",
    )
    asset = SimpleNamespace(
        IsA=lambda schema: False,
        GetCustomDataByKey=lambda key: {
            "spec_type": ARTICULATION_SPEC_TYPE,
        },
        GetPath=lambda: "/World/Object",
    )
    objects = SimpleNamespace(GetChildren=lambda: [asset])
    stage = SimpleNamespace(
        Traverse=lambda: [physics, asset],
        GetPrimAtPath=lambda path: {
            "/World/Objects": objects,
        }.get(path, asset),
        GetTimeCodesPerSecond=lambda: 60,
    )
    context = SimpleNamespace(
        open_stage=lambda path: True,
        get_stage=lambda: stage,
        close_stage=lambda: None,
    )

    def get_context():
        if not boundary.allow:
            raise RuntimeError("Unexpected simulation entry")
        return context

    omni = ModuleType("omni")
    usd = ModuleType("omni.usd")
    usd.get_context = get_context
    omni.usd = usd
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.usd", usd)
    monkeypatch.setitem(
        sys.modules,
        "pxr",
        SimpleNamespace(
            PhysxSchema=SimpleNamespace(
                PhysxSceneAPI=lambda prim: SimpleNamespace(
                    GetTimeStepsPerSecondAttr=lambda: SimpleNamespace(
                        Get=lambda: 60,
                    ),
                ),
            ),
            UsdGeom=SimpleNamespace(
                GetStageUpAxis=lambda value: "z",
                Tokens=SimpleNamespace(
                    z="z", default_="default", render="render", proxy="proxy"
                ),
                GetStageMetersPerUnit=lambda value: 1,
                BBoxCache=lambda *args, **kwargs: SimpleNamespace(
                    ComputeWorldBound=lambda prim: SimpleNamespace(
                        ComputeAlignedRange=lambda: SimpleNamespace(
                            GetMin=lambda: (boundary.object_lower_x, 0, 0),
                            GetMax=lambda: (
                                boundary.object_lower_x + 0.1,
                                1,
                                1,
                            ),
                        ),
                    ),
                ),
            ),
            UsdPhysics=SimpleNamespace(Scene="physics-scene"),
            Usd=SimpleNamespace(
                PrimRange=lambda root: [],
                TimeCode=SimpleNamespace(Default=lambda: 0),
            ),
            UsdUtils=SimpleNamespace(
                FlattenLayerStack=lambda value: SimpleNamespace(
                    ExportToString=lambda: "settled USD content",
                ),
            ),
        ),
    )

    class Simulation:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def reset(self):
            pass

        def step(self, *, render):
            pass

        def stop(self):
            if boundary.on_stop is not None:
                boundary.on_stop()

        def render(self):
            pass

        def get_physics_dt(self):
            return 1 / 60

    simulation = Simulation()
    boundary.simulation = simulation
    monkeypatch.setitem(
        sys.modules,
        "robo_orchard_sim.ext.sim.context",
        SimpleNamespace(SimulationContextManager=lambda cfg: simulation),
    )
    viewer = SimpleNamespace(eye=(1, 1, 1), lookat=(0, 0, 0))
    boundary.viewer = viewer
    configuration = SimpleNamespace(copy=lambda: SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "robo_orchard_sim.orchard_env.scene.room_table_scene",
        SimpleNamespace(
            RoomTableScene=lambda: SimpleNamespace(
                get_sim_cfg=lambda: configuration,
                get_viewer_cfg=lambda: viewer,
            )
        ),
    )

    class ModelConfig:
        def __init__(self, **kwargs):
            self.prim_path = kwargs["prim_path"]

        def class_type(self, cfg):
            return SimpleNamespace(
                cfg=cfg,
                is_initialized=True,
                body_names=[],
                joint_names=[],
                data=SimpleNamespace(
                    body_link_pose_w=np.empty((1, 0, 7)),
                    joint_pos=np.empty((1, 0)),
                ),
                update=lambda timestep: None,
            )

    monkeypatch.setitem(
        sys.modules,
        "robo_orchard_sim.ext.models.assets.articulation",
        SimpleNamespace(ArticulationCfg=ModelConfig),
    )
    monkeypatch.setitem(
        sys.modules,
        "robo_orchard_sim.ext.models.assets.rigid_object",
        SimpleNamespace(RigidObjectCfg=ModelConfig),
    )

    class Camera:
        updates_enabled = True

        def set_position_world(self, position, *, rotate):
            boundary.camera_position = tuple(position)

        def set_look_target_world(self, target, *, rotate):
            boundary.camera_target = tuple(target)

        def capture_viewport_to_buffer(self, callback, *, on_error_fn):
            image = SimpleNamespace(
                cpu=lambda: SimpleNamespace(
                    numpy=lambda: np.zeros((2, 2, 4), dtype=np.uint8),
                )
            )
            callback(image)

    monkeypatch.setitem(
        sys.modules,
        "robo_orchard_sim.ext.sim.viewports",
        SimpleNamespace(ViewportCamera=Camera),
    )
    return boundary


def test_run_physics_settled_object_crosses_reserved_region_rejects_outputs(
    tmp_path, simulator_boundary
):
    source = tmp_path / "source.usda"
    source.write_bytes(b"source content")
    output = tmp_path / "output.usda"
    screenshot = tmp_path / "view.png"
    simulator_boundary.allow = True
    simulator_boundary.on_stop = lambda: setattr(
        simulator_boundary, "object_lower_x", 0.2
    )
    with pytest.raises(ValueError, match="world X.*0.2"):
        run_physics(
            SimpleNamespace(is_running=lambda: True),
            source,
            1,
            device="cpu",
            output=output,
            screenshot=screenshot,
        )
    assert not output.exists() and not screenshot.exists()


def test_run_physics_screenshot_uses_world_left_back_view(
    tmp_path, simulator_boundary
):
    lookat = (0.4, 0, 0.2)
    source = tmp_path / "source.usda"
    source.write_bytes(b"source content")
    screenshot = tmp_path / "view.png"
    simulator_boundary.allow = True
    simulator_boundary.viewer.lookat = lookat

    run_physics(object(), source, 1, device="cpu", screenshot=screenshot)

    assert (
        simulator_boundary.camera_position,
        simulator_boundary.camera_target,
        simulator_boundary.viewer.eye,
    ) == ((-1.2, 2.0, 1.4), lookat, (1, 1, 1))
    assert screenshot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize(
    "alias", ["source", "output", "source_symlink", "parent_symlink"]
)
def test_run_physics_screenshot_alias_rejects_conflict_before_simulation(
    tmp_path, simulator_boundary, replace, alias
):
    source = tmp_path / "source.usda"
    source.write_bytes(b"source content")
    output = tmp_path / "new.usda"
    screenshot = source if alias.startswith("source") else output
    if alias == "source_symlink":
        screenshot = tmp_path / "alias.png"
        screenshot.symlink_to(source)
    elif alias == "parent_symlink":
        directory = tmp_path / "alias"
        directory.symlink_to(tmp_path, target_is_directory=True)
        screenshot = directory / output.name

    with pytest.raises(ValueError, match="conflict"):
        run_physics(
            object(),
            source,
            1,
            device="cpu",
            output=output,
            screenshot=screenshot,
            replace=replace,
        )

    assert source.read_bytes() == b"source content"


@pytest.mark.parametrize("destination", ["usd", "png"])
@pytest.mark.parametrize("dangling", [False, True])
def test_run_physics_replace_existing_destination_preserves_file(
    tmp_path, simulator_boundary, destination, dangling
):
    source = tmp_path / "source.usda"
    source.write_bytes(b"source content")
    output = tmp_path / "new.usda"
    screenshot = tmp_path / "view.png"
    protected = output if destination == "usd" else screenshot
    target = tmp_path / "missing"
    if dangling:
        protected.symlink_to(target)
    else:
        protected.write_bytes(b"user content")

    with pytest.raises(FileExistsError):
        run_physics(
            object(),
            source,
            1,
            device="cpu",
            output=output,
            screenshot=screenshot,
            replace=True,
        )

    if dangling:
        assert protected.is_symlink() and not target.exists()
    else:
        assert protected.read_bytes() == b"user content"


@pytest.mark.parametrize("destination", ["usd", "png"])
def test_run_physics_replace_destination_created_during_settle_preserves_file(
    tmp_path, simulator_boundary, destination
):
    source = tmp_path / "source.usda"
    source.write_bytes(b"source content")
    output = tmp_path / "new.usda"
    screenshot = tmp_path / "view.png"
    protected = output if destination == "usd" else screenshot
    simulator_boundary.allow = True
    simulator_boundary.on_stop = lambda: protected.write_bytes(b"user content")

    with pytest.raises(FileExistsError):
        run_physics(
            object(),
            source,
            1,
            device="cpu",
            output=output,
            screenshot=screenshot,
            replace=True,
        )

    assert protected.read_bytes() == b"user content"


@pytest.mark.parametrize("destination", ["source", "source_symlink", "new"])
def test_run_physics_replace_authorized_destination_saves_usd(
    tmp_path, simulator_boundary, destination
):
    source = tmp_path / "source.usda"
    source.write_bytes(b"source content")
    output = source if destination == "source" else tmp_path / "output.usda"
    if destination == "source_symlink":
        output.symlink_to(source)
    simulator_boundary.allow = True

    run_physics(object(), source, 1, device="cpu", output=output, replace=True)

    assert output.read_bytes() == b"settled USD content"
    if destination == "new":
        assert source.read_bytes() == b"source content"


def test_capture_screenshot_explicit_replace_saves_png(
    tmp_path, simulator_boundary
):
    screenshot = tmp_path / "view.png"
    screenshot.write_bytes(b"old image")

    result = capture_screenshot(
        object(),
        simulator_boundary.simulation,
        screenshot,
        simulator_boundary.viewer,
        replace=True,
    )

    assert result == screenshot
    assert screenshot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("destination", ["source", "output", "alias"])
def test_check_settle_outputs_screenshot_alias_rejects_conflict(
    tmp_path, replace, destination
):
    source = tmp_path / "source.usda"
    source.write_bytes(b"source content")
    output = tmp_path / "new.usda"
    screenshot = source if destination != "output" else output
    if destination == "alias":
        screenshot = tmp_path / "alias.png"
        screenshot.symlink_to(source)

    with pytest.raises(ValueError, match="conflict"):
        scene_builder.check_settle_outputs(
            source,
            output,
            screenshot=screenshot,
            replace=replace,
        )

    assert source.read_bytes() == b"source content"


@pytest.mark.parametrize("destination", ["usd", "png"])
@pytest.mark.parametrize("dangling", [False, True])
def test_check_settle_outputs_replace_existing_destination_preserves_file(
    tmp_path, destination, dangling
):
    source = tmp_path / "source.usda"
    source.write_bytes(b"source content")
    output = tmp_path / "new.usda"
    screenshot = tmp_path / "view.png"
    protected = output if destination == "usd" else screenshot
    target = tmp_path / "missing"
    if dangling:
        protected.symlink_to(target)
    else:
        protected.write_bytes(b"user content")

    with pytest.raises(FileExistsError):
        scene_builder.check_settle_outputs(
            source,
            output,
            screenshot=screenshot,
            replace=True,
        )

    if dangling:
        assert protected.is_symlink() and not target.exists()
    else:
        assert protected.read_bytes() == b"user content"


@pytest.mark.parametrize("destination", ["source", "alias", "new", "none"])
def test_check_settle_outputs_authorized_paths_returns_canonical_paths(
    tmp_path, monkeypatch, destination
):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source.usda"
    source.write_bytes(b"source content")
    output = source if destination == "source" else tmp_path / "new.usda"
    if destination == "alias":
        output.symlink_to(source)
    elif destination == "none":
        output = None
    screenshot = tmp_path / "view.png"

    result = scene_builder.check_settle_outputs(
        "source.usda",
        output,
        screenshot="view.png",
        replace=True,
    )

    assert result == (
        source.resolve(),
        output.resolve() if output is not None else None,
        screenshot.resolve(),
    )


def test_check_settle_outputs_in_place_without_replace_preserves_source(
    tmp_path,
):
    source = tmp_path / "source.usda"
    source.write_bytes(b"source content")

    with pytest.raises(FileExistsError):
        scene_builder.check_settle_outputs(source, source)

    assert source.read_bytes() == b"source content"
