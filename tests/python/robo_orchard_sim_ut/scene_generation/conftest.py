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

"""Small real USD/Registry fixtures; no task or robot is constructed."""

import json

import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from robo_orchard_sim.asset_manager.registry.registry import AssetRegistry
from robo_orchard_sim.asset_manager.registry.spec_builders import (
    build_articulated_object_spec,
)
from robo_orchard_sim.ext.cfg_wrappers.sim.schemas import (
    RigidBodyPropertiesCfg,
)
from robo_orchard_sim.ext.cfg_wrappers.sim.simulation_cfg import SimulationCfg
from robo_orchard_sim.ext.cfg_wrappers.sim.spawners import UsdFileCfg
from robo_orchard_sim.ext.models.assets.asset_cfg import AssetBaseCfg
from robo_orchard_sim.ext.models.assets.xform_asset import XFormPrimAsset
from robo_orchard_sim.orchard_env.scene.room_table_scene import RoomTableScene


def create_body(stage, path, position, size=0.1):
    body = UsdGeom.Xform.Define(stage, path)
    body.AddTranslateOp().Set(Gf.Vec3d(*position))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    cube = UsdGeom.Cube.Define(stage, path + "/geometry")
    cube.CreateSizeAttr(size)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return body.GetPrim()


@pytest.fixture
def asset_registry(tmp_path):
    root = tmp_path / "library"
    for kind, spec_type in [
        ("rigid", "usd.rigid_object"),
        ("articulated", "usd.articulation"),
    ]:
        directory = root / "test" / "test" / kind
        directory.mkdir(parents=True)
        stage = Usd.Stage.CreateNew(str(directory / (kind + ".usd")))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        root_prim = UsdGeom.Xform.Define(stage, "/Root").GetPrim()
        stage.SetDefaultPrim(root_prim)
        if kind == "rigid":
            UsdPhysics.RigidBodyAPI.Apply(root_prim)
            geometry = UsdGeom.Cube.Define(stage, "/Root/geometry")
            geometry.CreateSizeAttr(0.1)
            geometry.AddTranslateOp().Set(Gf.Vec3d(0.03, -0.01, 0.05))
            UsdPhysics.CollisionAPI.Apply(geometry.GetPrim())
        else:
            base = create_body(stage, "/Root/base", (0, 0, 0.2))
            create_body(stage, "/Root/lid", (0, 0, 0.4))
            UsdPhysics.ArticulationRootAPI.Apply(base)
            fixed = UsdPhysics.FixedJoint.Define(stage, "/Root/fixed")
            fixed.CreateBody1Rel().SetTargets(["/Root/base"])
            fixed.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.2))
            joint = UsdPhysics.RevoluteJoint.Define(stage, "/Root/hinge")
            joint.CreateBody0Rel().SetTargets(["/Root/base"])
            joint.CreateBody1Rel().SetTargets(["/Root/lid"])
            joint.CreateAxisAttr("Y")
            joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.1))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, -0.1))
            joint.CreateLowerLimitAttr(-90)
            joint.CreateUpperLimitAttr(90)
        stage.GetRootLayer().Save()
        (directory / (kind + ".urdf")).write_text(f"""<robot name="{kind}">
          <link name="body"><inertial><mass value="0.17"/></inertial>
          <extra_info><uuid>{kind}</uuid><domain>test</domain>
          <super_category>test</super_category><category>cube</category>
          <name>{kind}</name><description>test asset</description>
          <spec_type>{spec_type}</spec_type><real_height>0.1</real_height>
          </extra_info></link></robot>""")
        (directory / "interaction.json").write_text(
            json.dumps({"interaction": {}})
        )
        if kind == "articulated":
            (directory / "metadata.json").write_text(
                json.dumps(
                    {
                        "uuid": kind,
                        "articulation": {
                            "root": {"fix_root_link": True},
                            "joints": [
                                {
                                    "joint_name": "hinge",
                                    "semantic_name": "lid",
                                    "outcome_link": "lid",
                                    "operations": {
                                        "open": {
                                            "interaction_link": "lid",
                                            "initial_joint_position": 0.65,
                                            "target_joint_fraction": 1.0,
                                        }
                                    },
                                }
                            ],
                        },
                    }
                )
            )
    registry = AssetRegistry(str(root))

    def configured_articulation(meta, name, role, config):
        spec = build_articulated_object_spec(meta, name, role, config)
        spec.template_cfg.init_state.joint_pos = {"hinge": 0.65}
        return spec

    registry.register_spec_builder(
        "usd.articulation", configured_articulation, replace=True
    )
    return registry


@pytest.fixture
def tabletop(tmp_path):
    path = tmp_path / "table.usda"
    stage = Usd.Stage.CreateNew(str(path))
    root = create_body(stage, "/Table", (0, 0, 0), size=1.0)
    UsdGeom.Xformable(root).AddScaleOp().Set(Gf.Vec3f(1, 1, 0.1))
    stage.SetDefaultPrim(root)
    stage.GetRootLayer().Save()

    class TestTableScene(RoomTableScene):
        def get_assets_cfg(self):
            return {
                "background": {
                    "table": AssetBaseCfg(
                        class_type=XFormPrimAsset,
                        prim_path="/World/Background/table",
                        init_state=AssetBaseCfg.InitialStateCfg(
                            pos=(0.5, 0, 0.45)
                        ),
                        spawn=UsdFileCfg(
                            usd_path=str(path),
                            rigid_props=RigidBodyPropertiesCfg(
                                kinematic_enabled=True
                            ),
                        ),
                    )
                }
            }

        def get_sim_cfg(self):
            return SimulationCfg(dt=1 / 60, device="cpu", use_fabric=False)

    return TestTableScene()
