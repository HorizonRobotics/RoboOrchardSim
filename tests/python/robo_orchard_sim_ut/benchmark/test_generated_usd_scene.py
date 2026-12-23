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

"""Generated USD geometry, runtime attachment, and source-state reset."""

import pytest
import torch
import yaml


def _build_scene(case, **params):
    from robo_orchard_sim.benchmark.base import SceneConfig, build_scene

    return build_scene(
        SceneConfig(
            type="generated_usd",
            params={"usd_path": str(case.source_path)},
            **params,
        ),
        registry=case.registry,
    )


@pytest.fixture
def fixed_place_config(generated_scene_case, monkeypatch):
    from robo_orchard_sim.benchmark import base as benchmark_base
    from robo_orchard_sim.orchard_env.embodiments.embodiment_base import (
        EmbodimentBase,
    )

    class NoRobotEmbodiment(EmbodimentBase):
        def __init__(self):
            pass

        def get_assets_cfg(self):
            return {}

    monkeypatch.setattr(
        benchmark_base, "build_embodiment", lambda cfg: NoRobotEmbodiment()
    )
    return {
        "scene": {
            "type": "generated_usd",
            "params": {"usd_path": generated_scene_case.source_path.name},
        },
        "embodiment": {"type": "panda_droid"},
        "task": {
            "params": {
                "instruction": " Lift {the right object}, then place it. ",
                "role_bindings": {
                    "pick": {"scene_name": "objects/banana_right"},
                    "place": {"scene_name": "objects/plate"},
                },
            }
        },
    }


def _build_scene_task(case, config, task_type="place_a2b"):
    from robo_orchard_sim.asset_manager.resolver import AssetResolver
    from robo_orchard_sim.benchmark import build_task

    path = case.source_path.with_name(f"{task_type}.yaml")
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return build_task(
        task_type,
        resolver=AssetResolver(case.registry),
        config_path=str(path),
    )


def _build_place_task(case, config):
    return _build_scene_task(case, config)


@pytest.mark.parametrize(
    ("scale", "body_scale", "local_point", "move_receiver", "expected"),
    [
        ((1.5, 1.5, 1.0), None, (0.06, 0.0, 0.0), True, True),
        ((1.5, 1.0, 1.0), None, (0.0, 0.06, 0.0), True, False),
        (
            (0.5, 0.5, 0.5),
            (2.0, 2.0, 2.0),
            (0.075, 0.0, 0.0),
            False,
            False,
        ),
    ],
)
def test_generated_receiver_world_scale_preserves_expected_xy_membership(
    generated_scene_case,
    fixed_place_config,
    scale,
    body_scale,
    local_point,
    move_receiver,
    expected,
):
    from isaaclab.utils.math import quat_apply
    from pxr import Gf, Usd, UsdGeom

    from robo_orchard_sim.ext.envs.env_base import IsaacEnvContextManager
    from robo_orchard_sim.task_components.validators.checkers import (
        WithinXYChecker,
    )
    from robo_orchard_sim.task_components.validators.role_scope import (
        RoleScope,
    )

    stage = Usd.Stage.Open(str(generated_scene_case.source_path))
    wrapper = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Objects/plate"))
    wrapper.AddRotateZOp().Set(30.0)
    wrapper.AddScaleOp().Set(Gf.Vec3d(*scale))
    if body_scale is not None:
        body = UsdGeom.Xformable(wrapper.GetPrim().GetChild("Asset"))
        body.AddScaleOp().Set(Gf.Vec3d(*body_scale))
    stage.GetRootLayer().Save()
    orchard = _build_place_task(generated_scene_case, fixed_place_config)
    subject_name, receiver_name = "objects/banana_right", "objects/plate"
    scope = RoleScope.from_role_members(
        {"pick": (subject_name,), "place": (receiver_name,)}
    )

    with IsaacEnvContextManager(
        orchard.to_isaac_env_cfg(), with_new_stage=True
    ) as env:
        receiver = env.scene[receiver_name]
        subject = env.scene[subject_name]
        if move_receiver:
            receiver.write_root_pose_to_sim(
                torch.tensor(
                    [[1.7, 0.3, 0.8, 0.5**0.5, 0.0, 0.0, 0.5**0.5]],
                    device=env.device,
                )
            )
        receiver_pose = receiver.root_physx_view.get_transforms()
        subject_pose = subject.data.root_state_w[:, :7].clone()
        subject_pose[:, :3] = receiver_pose[:, :3] + quat_apply(
            receiver_pose[:, [6, 3, 4, 5]],
            torch.tensor([local_point], device=env.device),
        )
        subject.write_root_pose_to_sim(subject_pose)
        observed = WithinXYChecker("pick", "place").evaluate(env, None, scope)

    assert observed.binary["within_xy"] == {
        (subject_name, receiver_name): expected
    }


@pytest.fixture
def sorting_config(generated_scene_case):
    return {
        "scene": {
            "type": "generated_usd",
            "params": {"usd_path": generated_scene_case.source_path.name},
        },
        "embodiment": {"type": "franka_panda"},
        "task": {
            "params": {
                "instruction": " Put both bananas on the plate. ",
                "placements": [
                    {"item": f"objects/{item}", "receiver": "objects/plate"}
                    for item in ("banana", "banana_right")
                ],
            },
        },
    }


def test_sorting_build_task_missing_config_path_reports_required_yaml():
    from robo_orchard_sim.benchmark.manipulation.sorting import (
        SortingTaskDefinition,
    )

    with pytest.raises(ValueError, match=r"config_path.*generated_usd"):
        SortingTaskDefinition.build()


def test_sorting_generated_scene_shared_receiver_preserves_source_assets(
    generated_scene_case, sorting_config
):
    orchard = _build_scene_task(
        generated_scene_case, sorting_config, "sorting"
    )

    assert set(orchard.to_isaac_env_cfg().scene.assets["objects"]) == {
        "banana",
        "banana_right",
        "plate",
        "drawer",
    }


def test_sorting_generated_scene_literal_instruction_preserves_text(
    generated_scene_case, sorting_config
):
    orchard = _build_scene_task(
        generated_scene_case, sorting_config, "sorting"
    )

    assert (
        orchard.task.instruction.render() == " Put both bananas on the plate. "
    )


@pytest.mark.parametrize("instruction", [None, 42, "", "  "])
def test_sorting_generated_scene_invalid_instruction_raises_value_error(
    generated_scene_case, sorting_config, instruction
):
    params = sorting_config["task"]["params"]
    if instruction is None:
        del params["instruction"]
    else:
        params["instruction"] = instruction

    with pytest.raises(ValueError, match=r"task\.params\.instruction"):
        _build_scene_task(generated_scene_case, sorting_config, "sorting")


@pytest.fixture
def exclusion_config(sorting_config):
    params = sorting_config["task"]["params"]
    params["instruction"] = "Put the right banana on the plate only."
    params["placements"] = params["placements"][1:]
    params["exclude"] = {"objects": ["objects/banana"]}
    return sorting_config


def test_exclusion_generated_scene_tracks_excluded_roots_without_role_binding(
    generated_scene_case, exclusion_config
):
    orchard = _build_scene_task(
        generated_scene_case, exclusion_config, "exclusion"
    )
    task = orchard.task
    assert (
        set(task.get_operable_scene_names()),
        tuple(ref.scene_name for ref in task.get_role_candidates("item")),
    ) == (
        {"objects/banana", "objects/banana_right", "objects/plate"},
        ("objects/banana_right",),
    )


@pytest.mark.parametrize(
    ("excluded", "message"),
    [
        ("objects/missing", "Unknown exclusion object"),
        ("objects/drawer", "must be rigid"),
    ],
)
def test_exclusion_invalid_excluded_roots_raise_configuration_error(
    generated_scene_case, exclusion_config, excluded, message
):
    exclusion_config["task"]["params"]["exclude"]["objects"] = [excluded]
    with pytest.raises(ValueError, match=message):
        _build_scene_task(generated_scene_case, exclusion_config, "exclusion")


@pytest.fixture
def joint_exclusion_config(sorting_config):
    sorting_config["task"]["params"] = {
        "instruction": "Open the top drawer, leaving the bottom one closed.",
        "joint_goals": [
            {
                "scene_name": "objects/drawer",
                "joint": "desktop_drawer_2_joint",
                "position_range": [0.2, 0.4],
            }
        ],
        "exclude": {
            "joints": [
                {
                    "scene_name": "objects/drawer",
                    "joint": "desktop_drawer_1_joint",
                    "position_range": [-0.01, 0.01],
                }
            ],
        },
    }
    return sorting_config


def test_exclusion_joint_only_yaml_builds_without_rigid_candidates(
    generated_scene_case, joint_exclusion_config
):
    orchard = _build_scene_task(
        generated_scene_case, joint_exclusion_config, "exclusion"
    )
    assert orchard.task.get_operable_scene_names() == []


@pytest.mark.parametrize(
    ("scene_name", "joint"),
    [
        pytest.param("objects/drawer", "missing", id="missing-joint"),
        pytest.param(
            "objects/banana", "desktop_drawer_2_joint", id="rigid-root"
        ),
    ],
)
def test_exclusion_unresolvable_scene_joint_raises_configuration_error(
    generated_scene_case, joint_exclusion_config, scene_name, joint
):
    goal = joint_exclusion_config["task"]["params"]["joint_goals"][0]
    goal.update(scene_name=scene_name, joint=joint)

    with pytest.raises(ValueError, match="Unknown exclusion joint"):
        _build_scene_task(
            generated_scene_case, joint_exclusion_config, "exclusion"
        )


@pytest.fixture
def fixed_pick_config(fixed_place_config):
    params = fixed_place_config["task"]["params"]
    params["instruction"] = " Lift {the right object}. "
    del params["role_bindings"]["place"]
    return fixed_place_config


@pytest.mark.parametrize("task_type", ["pick_category", "pick_attribute"])
def test_pick_generated_scene_with_swap_preserves_binding(
    generated_scene_case, fixed_pick_config, task_type
):
    from robo_orchard_sim.task_components.role_registry import TargetRef

    orchard = _build_scene_task(
        generated_scene_case, fixed_pick_config, task_type
    )
    assert orchard.task.get_role_candidates("pick", swap=True) == [
        TargetRef("objects/banana_right")
    ]


@pytest.mark.parametrize("task_type", ["pick_category", "pick_attribute"])
def test_pick_generated_scene_with_literal_instruction_preserves_text(
    generated_scene_case, fixed_pick_config, task_type
):
    orchard = _build_scene_task(
        generated_scene_case, fixed_pick_config, task_type
    )
    assert orchard.task.instruction.render() == " Lift {the right object}. "


def test_pick_generated_scene_reset_restores_bound_source_pose(
    generated_scene_case, fixed_pick_config
):
    from robo_orchard_sim.ext.envs.env_base import IsaacEnvContextManager

    orchard = _build_scene_task(
        generated_scene_case, fixed_pick_config, "pick_category"
    )
    with IsaacEnvContextManager(
        orchard.to_isaac_env_cfg(), with_new_stage=True
    ) as env:
        target = env.scene["objects/banana_right"]
        target.write_root_pose_to_sim(
            torch.tensor(
                [[2.0, 3.0, 4.0, 1.0, 0.0, 0.0, 0.0]], device=env.device
            )
        )
        env.reset(seed=42)
        assert target.data.root_pos_w[0].tolist() == pytest.approx(
            [0.5, -0.2, 0.5]
        )


@pytest.mark.parametrize(
    "scene_name", ["objects/banana_typo", "objects/drawer"]
)
def test_pick_generated_scene_invalid_rigid_binding_raises_value_error(
    generated_scene_case, fixed_pick_config, scene_name
):
    fixed_pick_config["task"]["params"]["role_bindings"]["pick"][
        "scene_name"
    ] = scene_name
    with pytest.raises(ValueError, match=scene_name):
        _build_scene_task(
            generated_scene_case, fixed_pick_config, "pick_category"
        )


def test_pick_generated_scene_dual_asset_sources_raises_value_error(
    generated_scene_case, fixed_pick_config
):
    fixed_pick_config["asset_configs"] = None
    with pytest.raises(ValueError, match="role_bindings.*asset_configs"):
        _build_scene_task(
            generated_scene_case, fixed_pick_config, "pick_category"
        )


def test_place_a2b_generated_scene_uses_exact_instance_bindings(
    generated_scene_case, fixed_place_config
):
    from robo_orchard_sim.task_components.role_registry import TargetRef

    orchard = _build_place_task(generated_scene_case, fixed_place_config)
    assert {
        role: orchard.task.get_role_candidates(role, swap=True)
        for role in ("pick", "place")
    } == {
        "pick": [TargetRef("objects/banana_right")],
        "place": [TargetRef("objects/plate")],
    }


def test_place_a2b_generated_instruction_preserves_literal_text(
    generated_scene_case, fixed_place_config
):
    orchard = _build_place_task(generated_scene_case, fixed_place_config)
    assert (
        orchard.task.instruction.render()
        == fixed_place_config["task"]["params"]["instruction"]
    )


def test_place_a2b_generated_scene_retains_source_asset_ownership(
    generated_scene_case, fixed_place_config
):
    orchard = _build_place_task(generated_scene_case, fixed_place_config)
    cfg = orchard.to_isaac_env_cfg()
    assert cfg.scene.assets["objects"]["banana_right"].spawn is None


def test_place_a2b_generated_scene_reset_uses_source_pose(
    generated_scene_case, fixed_place_config
):
    from robo_orchard_sim.ext.envs.managers.events.pose_reset import (
        PoseResetTermCfg,
    )

    orchard = _build_place_task(generated_scene_case, fixed_place_config)
    cfg = orchard.to_isaac_env_cfg()
    assert not any(
        isinstance(term, PoseResetTermCfg)
        for term in cfg.events.terms.values()
    )


def test_place_a2b_generated_multiple_rounds_raises_not_implemented_error(
    generated_scene_case, fixed_place_config
):
    orchard = _build_place_task(generated_scene_case, fixed_place_config)
    with pytest.raises(NotImplementedError, match="one round"):
        orchard.task.build_subtask_queue(seed=42, num_rounds=2)


@pytest.mark.parametrize("asset_configs", [None, {}, {"pick": {}}])
def test_place_a2b_generated_dual_asset_sources_raises_value_error(
    generated_scene_case, fixed_place_config, asset_configs
):
    fixed_place_config["asset_configs"] = asset_configs
    with pytest.raises(ValueError, match="role_bindings.*asset_configs"):
        _build_place_task(generated_scene_case, fixed_place_config)


def test_place_a2b_missing_asset_sources_raises_value_error(
    generated_scene_case, fixed_place_config
):
    del fixed_place_config["task"]["params"]["role_bindings"]
    with pytest.raises(ValueError, match="role_bindings.*asset_configs"):
        _build_place_task(generated_scene_case, fixed_place_config)


@pytest.mark.parametrize("asset_configs", [None, {}])
def test_place_a2b_sampled_empty_asset_configs_raises_value_error(
    generated_scene_case, fixed_place_config, asset_configs
):
    fixed_place_config["scene"] = {"type": "plane_table"}
    fixed_place_config["task"]["params"] = {}
    fixed_place_config["asset_configs"] = asset_configs
    with pytest.raises(ValueError, match="non-empty asset_configs"):
        _build_place_task(generated_scene_case, fixed_place_config)


def test_place_a2b_sampled_generated_scene_raises_value_error(
    generated_scene_case, fixed_place_config
):
    fixed_place_config["task"]["params"] = {}
    fixed_place_config["asset_configs"] = {"pick": {}}
    with pytest.raises(
        ValueError, match="generated_usd requires role_bindings"
    ):
        _build_place_task(generated_scene_case, fixed_place_config)


def test_place_a2b_bound_plane_scene_raises_value_error(
    generated_scene_case, fixed_place_config
):
    fixed_place_config["scene"] = {"type": "plane_table"}
    with pytest.raises(ValueError, match="role_bindings requires scene.type"):
        _build_place_task(generated_scene_case, fixed_place_config)


@pytest.mark.parametrize(
    ("scene_name", "match"),
    [
        ("objects/missing", "objects/missing"),
        ("objects/drawer", "rigid"),
        ("objects/banana_right", "different"),
        ("objects/banana", "asset filter"),
    ],
)
def test_place_a2b_generated_invalid_receiver_raises_value_error(
    generated_scene_case, fixed_place_config, scene_name, match
):
    fixed_place_config["task"]["params"]["role_bindings"]["place"][
        "scene_name"
    ] = scene_name
    with pytest.raises(ValueError, match=match):
        _build_place_task(generated_scene_case, fixed_place_config)


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"instruction": "  "}, "instruction"),
        ({"role_bindings": None}, "role_bindings"),
        ({"role_bindings": {}}, "role_bindings"),
        (
            {"role_bindings": {"pick": {"scene_name": "objects/banana"}}},
            "place",
        ),
        ({"pose_reset": {}}, "pose_reset"),
        ({"light_reset": {}}, "light_reset"),
        ({"texture_reset": {}}, "texture_reset"),
        ({"subtask_queue": []}, "subtask_queue"),
    ],
)
def test_place_a2b_generated_invalid_task_params_raises_value_error(
    generated_scene_case, fixed_place_config, params, match
):
    fixed_place_config["task"]["params"].update(params)
    with pytest.raises(ValueError, match=match):
        _build_place_task(generated_scene_case, fixed_place_config)


def test_place_a2b_generated_template_instruction_raises_value_error(
    generated_scene_case, fixed_place_config
):
    fixed_place_config["instruction"] = {"template": "place_a2b_default"}
    with pytest.raises(ValueError, match="top-level instruction"):
        _build_place_task(generated_scene_case, fixed_place_config)


def test_place_a2b_sampled_literal_instruction_raises_value_error(
    generated_scene_case, fixed_place_config
):
    fixed_place_config["scene"] = {"type": "room_table"}
    del fixed_place_config["task"]["params"]["role_bindings"]
    fixed_place_config["asset_configs"] = {"pick": {}}
    with pytest.raises(ValueError, match=r"task.params.instruction"):
        _build_place_task(generated_scene_case, fixed_place_config)


def test_place_a2b_sampled_roles_allow_multiple_rounds(
    generated_scene_case, fixed_place_config
):
    from robo_orchard_sim.task_components.role_registry import TargetRef

    fixed_place_config["scene"] = {"type": "plane_table"}
    fixed_place_config["task"]["params"] = {}
    fixed_place_config["instruction"] = {
        "template": "place_a2b_default",
        "template_mode": "fixed",
    }
    fixed_place_config["asset_configs"] = {
        "pick": {"uuid": "test-banana", "prim_name": "sampled_banana"},
        "place": {"uuid": "test-plate", "prim_name": "sampled_plate"},
    }
    orchard = _build_place_task(generated_scene_case, fixed_place_config)
    expected = {
        "pick": TargetRef("objects/sampled_banana"),
        "place": TargetRef("objects/sampled_plate"),
    }
    assert orchard.task.build_subtask_queue(seed=42, num_rounds=2) == [
        expected,
        expected,
    ]


def test_generated_usd_scene_multiple_environments_raises_value_error(
    generated_scene_case,
):
    with pytest.raises(ValueError, match="num_envs"):
        _build_scene(generated_scene_case, num_envs=2)


def test_generated_usd_scene_composition_preserves_relative_reference_origin(
    generated_scene_case,
):
    from pxr import Usd

    from robo_orchard_sim.ext.models.scenes.interactive_scene import (
        compose_generated_source,
    )

    before = generated_scene_case.source_path.read_bytes()
    stage = Usd.Stage.CreateInMemory()
    compose_generated_source(stage, str(generated_scene_case.source_path))
    assert (
        bool(stage.GetPrimAtPath("/World/Objects/banana/Asset")),
        stage.GetEditTarget().GetLayer() == stage.GetSessionLayer(),
        generated_scene_case.source_path.read_bytes(),
    ) == (True, True, before)


def test_generated_usd_scene_conflicting_prim_raises_value_error(
    generated_scene_case,
):
    from pxr import Usd, UsdGeom

    from robo_orchard_sim.ext.models.scenes.interactive_scene import (
        compose_generated_source,
    )

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/Objects/banana")
    with pytest.raises(ValueError, match="conflict"):
        compose_generated_source(stage, str(generated_scene_case.source_path))


def test_generated_usd_scene_original_runtime_initializes_typed_assets(
    generated_scene_case,
):
    from robo_orchard_sim.ext.envs.env_base import IsaacEnvContextManager
    from robo_orchard_sim.ext.envs.manager_based_env import (
        IsaacManagerBasedEnvCfg,
    )
    from robo_orchard_sim.ext.models.assets.articulation import Articulation
    from robo_orchard_sim.ext.models.assets.rigid_object import RigidObject
    from robo_orchard_sim.ext.models.scenes.asset_scene import AssetSceneCfg

    scene = _build_scene(generated_scene_case)
    cfg = IsaacManagerBasedEnvCfg(
        decimation=1,
        scene=AssetSceneCfg(
            num_envs=1,
            env_spacing=2.5,
            assets=scene.get_assets_cfg(),
            usd_source=scene.get_usd_source(),
        ),
    )
    before = generated_scene_case.source_path.read_bytes()
    with IsaacEnvContextManager(cfg, with_new_stage=True) as env:
        assert (
            isinstance(env.scene["objects/banana"], RigidObject),
            isinstance(env.scene["objects/drawer"], Articulation),
            set(env.scene["objects/drawer"].joint_names),
            generated_scene_case.source_path.read_bytes(),
        ) == (
            True,
            True,
            {"desktop_drawer_1_joint", "desktop_drawer_2_joint"},
            before,
        )


@pytest.fixture
def generated_source_stage(tmp_path):
    from pxr import Usd, UsdGeom

    path = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World/Objects")
    return stage, path


def _add_rigid_object(stage, name="banana", uuid="test-banana"):
    from pxr import UsdGeom, UsdPhysics

    wrapper = UsdGeom.Xform.Define(stage, f"/World/Objects/{name}")
    wrapper.GetPrim().SetCustomDataByKey(
        "sceneGeneration",
        {
            "uuid": uuid,
            "usd_path": "test-asset.usda",
            "spec_type": "usd.rigid_object",
        },
    )
    cube = UsdGeom.Cube.Define(stage, f"{wrapper.GetPath()}/Asset")
    cube.CreateSizeAttr(0.1)
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    return wrapper, cube


def test_generated_usd_parent_transform_returns_world_geometry(
    generated_source_stage,
):
    from pxr import Gf, UsdGeom

    from robo_orchard_sim.utils.generated_usd import read_generated_usd

    stage, path = generated_source_stage
    objects = UsdGeom.Xform(stage.GetPrimAtPath("/World/Objects"))
    objects.AddTranslateOp().Set(Gf.Vec3d(5.0, -2.0, 1.0))
    wrapper, cube = _add_rigid_object(stage)
    wrapper.AddTranslateOp().Set(Gf.Vec3d(1.0, 3.0, 2.0))
    cube.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.4, 0.0))
    stage.GetRootLayer().Save()
    source = read_generated_usd(path)
    assert source.instances[0].center_world == pytest.approx((6.0, 1.4, 3.0))


def test_generated_usd_reused_uuid_returns_distinct_instances(
    generated_source_stage,
):
    from robo_orchard_sim.utils.generated_usd import read_generated_usd

    stage, path = generated_source_stage
    _add_rigid_object(stage, "banana_left")
    _add_rigid_object(stage, "banana_right")
    stage.GetRootLayer().Save()
    source = read_generated_usd(path)
    assert {instance.scene_name for instance in source.instances} == {
        "objects/banana_left",
        "objects/banana_right",
    }


@pytest.mark.parametrize("metadata", [{}, {"uuid": "test-banana"}])
def test_generated_usd_incomplete_metadata_raises_value_error(
    generated_source_stage, metadata
):
    from robo_orchard_sim.utils.generated_usd import read_generated_usd

    stage, path = generated_source_stage
    wrapper, _ = _add_rigid_object(stage)
    wrapper.GetPrim().SetCustomDataByKey("sceneGeneration", metadata)
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="metadata"):
        read_generated_usd(path)


def test_generated_usd_source_body_returns_composed_pose_and_velocities(
    generated_source_stage,
):
    import math

    from pxr import Gf, UsdPhysics

    from robo_orchard_sim.utils.generated_usd import read_generated_usd

    stage, path = generated_source_stage
    wrapper, cube = _add_rigid_object(stage)
    wrapper.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
    cube.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.1, 0.0))
    body = UsdPhysics.RigidBodyAPI(cube.GetPrim())
    body.CreateVelocityAttr(Gf.Vec3f(0.1, 0.2, 0.3))
    body.CreateAngularVelocityAttr(Gf.Vec3f(0.0, 0.0, 90.0))
    stage.GetRootLayer().Save()
    instance = read_generated_usd(path).instances[0]
    assert (
        instance.root_state.pose_world,
        instance.root_state.linear_velocity,
        instance.root_state.angular_velocity,
    ) == (
        pytest.approx((1.0, 2.1, 3.0, 1.0, 0.0, 0.0, 0.0)),
        pytest.approx((0.1, 0.2, 0.3)),
        pytest.approx((0.0, 0.0, math.pi / 2)),
    )


@pytest.mark.parametrize("angular", [False, True])
def test_generated_usd_articulation_returns_authored_joint_and_root_state(
    generated_source_stage, angular
):
    import math

    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    from robo_orchard_sim.utils.generated_usd import read_generated_usd

    stage, path = generated_source_stage
    wrapper = UsdGeom.Xform.Define(stage, "/World/Objects/cabinet")
    wrapper.GetPrim().SetCustomDataByKey(
        "sceneGeneration",
        {
            "uuid": "cabinet",
            "usd_path": "cabinet.usda",
            "spec_type": "usd.articulation",
        },
    )
    root = UsdGeom.Xform.Define(stage, f"{wrapper.GetPath()}/Asset")
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    for name in ("base", "drawer"):
        body = UsdGeom.Cube.Define(stage, f"{root.GetPath()}/{name}")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdGeom.Xformable(
        stage.GetPrimAtPath(f"{root.GetPath()}/base")
    ).AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
    joint_type = (
        UsdPhysics.RevoluteJoint if angular else UsdPhysics.PrismaticJoint
    )
    joint = joint_type.Define(stage, f"{root.GetPath()}/joint")
    joint.CreateBody0Rel().SetTargets([f"{root.GetPath()}/base"])
    joint.CreateBody1Rel().SetTargets([f"{root.GetPath()}/drawer"])
    state = PhysxSchema.JointStateAPI.Apply(
        joint.GetPrim(), "angular" if angular else "linear"
    )
    state.CreatePositionAttr(30.0 if angular else 0.12)
    state.CreateVelocityAttr(15.0 if angular else 0.03)
    stage.GetRootLayer().Save()
    instance = read_generated_usd(path).instances[0]
    assert (
        instance.root_state.prim_path,
        {body.name for body in instance.body_states},
        instance.joint_states[0].name,
        instance.joint_states[0].position,
        instance.joint_states[0].velocity,
    ) == (
        "/World/Objects/cabinet/Asset/base",
        {"base", "drawer"},
        "joint",
        pytest.approx(math.radians(30) if angular else 0.12),
        pytest.approx(math.radians(15) if angular else 0.03),
    )


def test_generated_usd_relative_reference_returns_rotated_scaled_geometry(
    generated_source_stage,
):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from robo_orchard_sim.utils.generated_usd import read_generated_usd

    stage, path = generated_source_stage
    asset_path = path.parent / "asset.usda"
    asset_stage = Usd.Stage.CreateNew(str(asset_path))
    cube = UsdGeom.Cube.Define(asset_stage, "/asset")
    asset_stage.SetDefaultPrim(cube.GetPrim())
    cube.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    asset_stage.GetRootLayer().Save()
    wrapper, _ = _add_rigid_object(stage)
    stage.RemovePrim(f"{wrapper.GetPath()}/Asset")
    asset = stage.DefinePrim(f"{wrapper.GetPath()}/Asset")
    asset.GetReferences().AddReference("asset.usda")
    wrapper.AddRotateZOp().Set(90.0)
    wrapper.AddScaleOp().Set(Gf.Vec3f(2.0, 3.0, 1.0))
    stage.GetRootLayer().Save()
    instance = read_generated_usd(path).instances[0]
    assert instance.center_world == pytest.approx((0.0, 2.0, 0.0))


def test_generated_usd_missing_reference_raises_value_error(
    generated_source_stage,
):
    from robo_orchard_sim.utils.generated_usd import read_generated_usd

    stage, path = generated_source_stage
    _, cube = _add_rigid_object(stage)
    cube.GetPrim().GetReferences().AddReference("missing.usda")
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="composition"):
        read_generated_usd(path)


@pytest.mark.parametrize("malformation", ["up_axis", "units", "spec_type"])
def test_generated_usd_invalid_source_format_raises_value_error(
    generated_source_stage, malformation
):
    from pxr import UsdGeom

    from robo_orchard_sim.utils.generated_usd import read_generated_usd

    stage, path = generated_source_stage
    wrapper, _ = _add_rigid_object(stage)
    if malformation == "up_axis":
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    elif malformation == "units":
        UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    else:
        wrapper.GetPrim().SetCustomDataByKey(
            "sceneGeneration:spec_type", "usd.unknown"
        )
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError):
        read_generated_usd(path)


def test_generated_usd_reset_modified_drawer_restores_source_joint_and_targets(
    generated_drawer_env,
):
    env, _ = generated_drawer_env
    drawer = env.scene["objects/drawer"]
    positions = torch.tensor(
        [
            [
                0.12 if name == "desktop_drawer_2_joint" else 0.0
                for name in drawer.joint_names
            ]
        ],
        device=env.device,
    )
    drawer.write_joint_state_to_sim(
        torch.zeros_like(positions), torch.ones_like(positions)
    )
    drawer.set_joint_position_target(torch.zeros_like(positions))
    drawer.set_joint_velocity_target(torch.ones_like(positions))
    env.reset(seed=0)
    assert (
        drawer.data.joint_pos[0].tolist(),
        drawer.data.joint_vel[0].tolist(),
        drawer.data.joint_pos_target[0].tolist(),
        drawer.data.joint_vel_target[0].tolist(),
    ) == (
        pytest.approx(positions[0].tolist()),
        pytest.approx([0.0, 0.0]),
        pytest.approx(positions[0].tolist()),
        pytest.approx([0.0, 0.0]),
    )


def test_generated_usd_reset_modified_rigid_restores_world_pose_and_velocity(
    generated_drawer_env,
):
    env, case = generated_drawer_env
    before = case.source_path.read_bytes()
    banana = env.scene["objects/banana"]
    pose = torch.tensor(
        [[2.0, 3.0, 4.0, 1.0, 0.0, 0.0, 0.0]], device=env.device
    )
    for seed in range(2):
        banana.write_root_pose_to_sim(pose)
        banana.write_root_velocity_to_sim(
            torch.ones((1, 6), device=env.device)
        )
        env.reset(seed=seed)
        assert banana.data.root_state_w[0].tolist() == pytest.approx(
            [0.5, 0.2, 0.5, 1.0, 0.0, 0.0, 0.0] + [0.0] * 6
        )
    assert case.source_path.read_bytes() == before
