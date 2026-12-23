# Project RoboOrchard
#
# Copyright (c) 2024 Horizon Robotics. All Rights Reserved.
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


import json
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import xdist

from robo_orchard_sim.launcher import SimpleIsaacAppLauncher

# from robo_orchard_core.utils.logging import LoggerManager

# logger = LoggerManager().get_child(__name__)

# LoggerManager().set_level(logging.DEBUG)

if TYPE_CHECKING:
    from omni.isaac.kit import SimulationApp  # noqa: E402

launcher = SimpleIsaacAppLauncher(enable_cameras=True, virtual_display=True)

# launcher = SimpleIsaacAppLauncher(
#     enable_cameras=True, virtual_display=False, headless=True, livestream=1
# )


@pytest.fixture(scope="session", autouse=True)
def app() -> "SimulationApp":  # type: ignore
    """Fixture to create a SimulationApp instance for the entire test session.

    The simulation app is a singleton instance that is created once and used
    throughout the whole test session. Any test that requires a simulation app
    can use this fixture to get the instance.
    """
    # virtual_display=True is required to manager global env
    # to a virtual display for testing.
    global launcher
    yield launcher.app  # type: ignore
    del launcher


@pytest.fixture(scope="session")
def is_xdist_worker(request) -> bool:
    return xdist.is_xdist_worker(request)


@pytest.fixture
def generated_scene_case(tmp_path):
    """A real indexed source with repeated rigid instances and two drawers."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

    from robo_orchard_sim.asset_manager.registry import (
        SCHEMA_VERSION,
        AssetRegistry,
    )

    rows = []
    asset_paths = {}
    for name in ("banana", "plate", "drawer"):
        asset_path = tmp_path / f"{name}.usda"
        asset_paths[name] = asset_path
        stage = Usd.Stage.CreateNew(str(asset_path))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        if name != "drawer":
            cube = UsdGeom.Cube.Define(stage, "/asset")
            cube.CreateSizeAttr(0.1)
            UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(0.1)
            stage.SetDefaultPrim(cube.GetPrim())
            metadata_path = ""
            spec_type = "usd.rigid_object"
        else:
            root = UsdGeom.Xform.Define(stage, "/asset")
            stage.SetDefaultPrim(root.GetPrim())
            joint_metadata = []
            for body_name, height in (
                ("base", 0.0),
                ("desktop_drawer_1", 0.1),
                ("desktop_drawer_2", 0.3),
            ):
                body = UsdGeom.Cube.Define(stage, f"/asset/{body_name}")
                body.CreateSizeAttr(0.05)
                body.AddTranslateOp().Set(
                    Gf.Vec3d(
                        0.12 if body_name == "desktop_drawer_2" else 0.0,
                        0.0,
                        height,
                    )
                )
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                UsdPhysics.CollisionAPI.Apply(body.GetPrim())
                UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(0.1)
            UsdPhysics.ArticulationRootAPI.Apply(
                stage.GetPrimAtPath("/asset/base")
            )
            anchor = UsdPhysics.FixedJoint.Define(stage, "/asset/anchor")
            anchor.CreateBody1Rel().SetTargets(["/asset/base"])
            for number, height in ((1, 0.1), (2, 0.3)):
                joint_name = f"desktop_drawer_{number}_joint"
                body_name = f"desktop_drawer_{number}"
                joint = UsdPhysics.PrismaticJoint.Define(
                    stage, f"/asset/{joint_name}"
                )
                joint.CreateBody0Rel().SetTargets(["/asset/base"])
                joint.CreateBody1Rel().SetTargets([f"/asset/{body_name}"])
                joint.CreateAxisAttr("X")
                joint.CreateLowerLimitAttr(0.0)
                joint.CreateUpperLimitAttr(0.4)
                joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, height))
                state = PhysxSchema.JointStateAPI.Apply(
                    joint.GetPrim(), "linear"
                )
                state.CreatePositionAttr(0.12 if number == 2 else 0.0)
                state.CreateVelocityAttr(0.0)
                joint_metadata.append(
                    {
                        "joint_name": joint_name,
                        "semantic_name": "upper drawer"
                        if number == 2
                        else "lower drawer",
                        "outcome_link": body_name,
                        "operations": {
                            operation: {
                                "interaction_link": body_name,
                                "initial_joint_position": 0.0
                                if operation == "open"
                                else 0.4,
                                "target_joint_fraction": 1.0
                                if operation == "open"
                                else 0.0,
                            }
                            for operation in ("open", "close")
                        },
                    }
                )
            metadata_path = str(tmp_path / "metadata.json")
            (tmp_path / "metadata.json").write_text(
                json.dumps(
                    {
                        "uuid": "test-drawer",
                        "articulation": {
                            "root": {"fix_root_link": True},
                            "joints": joint_metadata,
                        },
                    }
                )
            )
            spec_type = "usd.articulation"
        stage.GetRootLayer().Save()
        interaction_path = tmp_path / f"{name}-interaction.json"
        interaction_path.write_text(json.dumps({"interaction": {}}))
        caption_path = tmp_path / f"{name}-caption.json"
        caption_path.write_text(
            json.dumps(
                {
                    "uuid": f"test-{name}",
                    "raw": name,
                }
            )
        )
        rows.append(
            {
                "uuid": f"test-{name}",
                "asset_id": name,
                "relative_path": name,
                "domain": "test",
                "super_category": "test",
                "category": "cabinet" if name == "drawer" else name,
                "usd_path": str(asset_path),
                "urdf_path": "",
                "interaction_path": str(interaction_path),
                "caption_path": str(caption_path),
                "tags": ["is_container"]
                if name == "plate"
                else ["has_multi_joints"]
                if name == "drawer"
                else ["has_interactive_poses"],
                "metadata_path": metadata_path,
                "spec_type": spec_type,
                "real_mass": 0.1,
                "real_height": 0.1,
            }
        )
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {
            b"schema_version": SCHEMA_VERSION.encode(),
        }
    )
    index_path = tmp_path / "asset_index.parquet"
    pq.write_table(table, index_path)
    registry = AssetRegistry(
        str(tmp_path), index_path=index_path, auto_build_index=False
    )
    source_path = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(source_path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World/Objects")
    for name, asset_name, position in (
        ("banana", "banana", (0.5, 0.2, 0.5)),
        ("banana_right", "banana", (0.5, -0.2, 0.5)),
        ("plate", "plate", (0.8, 0.2, 0.5)),
        ("drawer", "drawer", (1.0, 0.0, 0.5)),
    ):
        wrapper = UsdGeom.Xform.Define(stage, f"/World/Objects/{name}")
        wrapper.AddTranslateOp().Set(Gf.Vec3d(*position))
        wrapper.GetPrim().SetCustomDataByKey(
            "sceneGeneration",
            {
                "uuid": f"test-{asset_name}",
                "usd_path": str(asset_paths[asset_name]),
                "spec_type": "usd.articulation"
                if asset_name == "drawer"
                else "usd.rigid_object",
            },
        )
        asset = stage.DefinePrim(f"{wrapper.GetPath()}/Asset")
        asset.GetReferences().AddReference(str(asset_paths[asset_name]))
        if asset_name == "drawer":
            anchor = UsdPhysics.FixedJoint(
                stage.GetPrimAtPath(f"{asset.GetPath()}/anchor")
            )
            anchor.CreateLocalPos0Attr(Gf.Vec3f(*position))
    stage.GetRootLayer().Save()
    return SimpleNamespace(
        source_path=source_path,
        registry=registry,
        asset_paths=asset_paths,
    )


@pytest.fixture
def generated_drawer_env(generated_scene_case):
    """Open a generated scene through the existing env lifecycle only."""
    from robo_orchard_sim.benchmark.base import SceneConfig, build_scene
    from robo_orchard_sim.ext.envs.env_base import IsaacEnvContextManager
    from robo_orchard_sim.ext.envs.manager_based_env import (
        IsaacManagerBasedEnvCfg,
    )
    from robo_orchard_sim.ext.models.scenes.asset_scene import AssetSceneCfg

    scene = build_scene(
        SceneConfig(
            type="generated_usd",
            params={"usd_path": str(generated_scene_case.source_path)},
        ),
        registry=generated_scene_case.registry,
    )
    cfg = IsaacManagerBasedEnvCfg(
        decimation=1,
        scene=AssetSceneCfg(
            num_envs=1,
            env_spacing=2.5,
            assets=scene.get_assets_cfg(),
            usd_source=scene.get_usd_source(),
        ),
        events=scene.get_event_cfg(),
    )
    with IsaacEnvContextManager(cfg, with_new_stage=True) as env:
        yield env, generated_scene_case


@pytest.fixture
def drawer_task_assets(generated_scene_case):
    from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets

    registry = generated_scene_case.registry
    drawer = registry.build_spec(
        registry.get_meta("test-drawer"), name="drawer", role="primary"
    )
    return TaskAssets(role_candidates={"primary": [drawer]})


@pytest.fixture
def banana_drawer_task_assets(generated_scene_case):
    from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets

    registry = generated_scene_case.registry
    return TaskAssets(
        role_candidates={
            role: [
                registry.build_spec(
                    registry.get_meta(uuid), name=name, role=role
                )
            ]
            for role, name, uuid in (
                ("pick", "banana", "test-banana"),
                ("place", "drawer", "test-drawer"),
            )
        }
    )


@pytest.fixture
def composite_task(generated_scene_case):
    from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets
    from robo_orchard_sim.orchard_env.task_templates.composite_params import (
        CompositeTaskParams,
    )
    from robo_orchard_sim.orchard_env.task_templates.composite_task import (
        CompositeStep,
        CompositeTask,
    )
    from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
        PlaceA2BTask,
    )
    from robo_orchard_sim.task_components.role_registry import TargetRef

    registry = generated_scene_case.registry
    banana = registry.build_spec(
        registry.get_meta("test-banana"), name="banana", role="pick"
    )
    plate = registry.build_spec(
        registry.get_meta("test-plate"), name="plate", role="place"
    )
    steps = []
    nodes = []
    for name in ("plate", "tray"):
        receiver = plate.model_copy(update={"name": name})
        bindings = {
            "pick": TargetRef("objects/banana"),
            "place": TargetRef(f"objects/{name}"),
        }
        instruction = f"put banana in {name}"
        steps.append(
            CompositeStep(
                id=name,
                task_type="place_a2b",
                instruction=instruction,
                task=PlaceA2BTask(
                    assets=TaskAssets(
                        role_candidates={
                            "pick": [banana],
                            "place": [receiver],
                        }
                    ),
                    role_bindings=bindings,
                ),
                role_bindings=bindings,
            )
        )
        nodes.append(
            {
                "id": name,
                "task_type": "place_a2b",
                "instruction": instruction,
                "role_bindings": bindings,
            }
        )
    return CompositeTask(
        params=CompositeTaskParams(
            full_instruction="put banana in plate then tray",
            subtask_queue=nodes,
        ),
        steps=tuple(steps),
    )


def share_fixtures(file_ends: str = "fixtures.py"):
    """Share fixtures from all test modules.

    Args:
        file_ends (str): The file ending to search for.

    """
    pytest_plugins = []
    here = os.path.dirname(os.path.realpath(__file__))

    def _as_module(root: str, path: str) -> str:
        path = os.path.join(root, path)
        path = path.replace(here, "")
        path = path.replace(".py", "")
        path = path.replace(os.path.sep, ".")[1:]
        return path

    for root, _, files in os.walk(here, topdown=True):
        pytest_plugins += [
            _as_module(root, f) for f in files if f.endswith(file_ends)
        ]
    return pytest_plugins


# pytest_plugins = share_fixtures()


# print("global shared fixtures: ", pytest_plugins)
