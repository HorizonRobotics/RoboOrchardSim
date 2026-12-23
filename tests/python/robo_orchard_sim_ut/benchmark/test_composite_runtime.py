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

"""Composite assembly, explicit bindings, and live drawer metrics."""

from contextlib import nullcontext
from dataclasses import replace
from shutil import copyfile

import pytest
import torch
import yaml

from robo_orchard_sim.task_components.role_registry import TargetRef


@pytest.fixture
def compiled_drawer_case(generated_scene_case, tmp_path):
    nodes = []
    for operation in ("open", "place", "close"):
        drawer = {
            "scene_name": "objects/drawer",
            "semantic_name": "upper drawer",
        }
        bindings = {"primary": {**drawer, "operation": operation}}
        if operation == "place":
            bindings = {
                "pick": {"scene_name": "objects/banana"},
                "place": drawer,
            }
        nodes.append(
            {
                "id": operation,
                "task_type": "place_a2b"
                if operation == "place"
                else "affordance",
                "instruction": operation + " the top drawer",
                "role_bindings": bindings,
            }
        )
    path = tmp_path / "composite.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "scene": {
                    "type": "generated_usd",
                    "params": {
                        "usd_path": str(generated_scene_case.source_path)
                    },
                },
                "embodiment": {"type": "panda_droid"},
                "task": {
                    "params": {
                        "full_instruction": "open, put banana in, close",
                        "subtask_queue": nodes,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return generated_scene_case, path


def _build_composite(case):
    from robo_orchard_sim.asset_manager.resolver import AssetResolver
    from robo_orchard_sim.benchmark import build_task

    source, path = case
    return build_task(
        "composite",
        resolver=AssetResolver(source.registry),
        config_path=str(path),
    )


def test_composite_definition_drawer_queue_returns_three_original_tasks(
    compiled_drawer_case,
):
    from robo_orchard_sim.orchard_env.task_templates import (
        AffordanceTask,
        PlaceA2BTask,
    )

    orchard = _build_composite(compiled_drawer_case)
    assert [type(step.task) for step in orchard.task.steps] == [
        AffordanceTask,
        PlaceA2BTask,
        AffordanceTask,
    ]


@pytest.mark.parametrize("mode", ["full", "subtask"])
def test_composite_stage_rate_unstarted_place_stage_counts_as_failure(
    app, compiled_drawer_case, generated_drawer_env, monkeypatch, mode
):
    from robo_orchard_sim.asset_manager.registry.build_index import (
        default_asset_index_path,
    )
    from robo_orchard_sim.ext.envs import env_base
    from robo_orchard_sim.pipeline.evaluator import (
        EvaluatorCfg,
        SummaryMetrics,
    )
    from robo_orchard_sim.policy.dummy.policy import DummyPolicyCfg

    source, path = compiled_drawer_case
    index_path = default_asset_index_path(path.parent)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source.registry.index_path, index_path)
    env, _ = generated_drawer_env
    monkeypatch.setattr(
        env_base,
        "IsaacEnvContextManager",
        lambda *args, **kwargs: nullcontext(env),
    )
    with EvaluatorCfg(
        task_name="composite",
        task_config_path=str(path),
        asset_root=str(path.parent),
        max_steps=0,
        max_settle_steps=1,
        instruction_mode=mode,
    )() as evaluator:
        result = evaluator.run_with_runtime(DummyPolicyCfg(), sim_app=app)

    rates = SummaryMetrics.from_results([result]).stage_success_rate
    assert rates.get("subtask_2/place_within_xy") == 0.0


def test_composite_definition_shared_objects_are_registered_once(
    compiled_drawer_case,
):
    orchard = _build_composite(compiled_drawer_case)
    assert set(orchard.to_isaac_env_cfg().scene.assets["objects"]) == {
        "banana",
        "banana_right",
        "plate",
        "drawer",
    }


@pytest.mark.parametrize("change", ["domain", "part_operation"])
def test_composite_definition_invalid_configuration_raises_value_error(
    compiled_drawer_case, change
):
    _, path = compiled_drawer_case
    payload = yaml.safe_load(path.read_text())
    node = payload["task"]["params"]["subtask_queue"][1]
    if change == "domain":
        node["role_candidates"] = {"pick": ["objects/banana_right"]}
    else:
        node["role_bindings"]["place"]["operation"] = "open"
    path.write_text(yaml.safe_dump(payload))
    with pytest.raises(ValueError):
        _build_composite(compiled_drawer_case)


def test_composite_config_shared_object_observations_return_union(
    composite_task,
):
    assert set(
        composite_task.get_observation_cfg().groups["/object"].terms
    ) == {
        "objects/banana_tf",
        "objects/plate_tf",
        "objects/tray_tf",
    }


def test_composite_config_source_owned_randomization_is_not_registered(
    composite_task,
):
    assert composite_task.get_event_cfg().terms == {}


def test_composite_config_conflicting_group_options_raises_value_error(
    composite_task,
):
    from robo_orchard_sim.orchard_env.task_templates.composite_task import (
        CompositeTask,
    )
    from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
        PlaceA2BTask,
    )

    class DifferentOptionsTask(PlaceA2BTask):
        def get_observation_cfg(self):
            cfg = super().get_observation_cfg()
            cfg.groups["/object"].concatenate_terms = True
            return cfg

    step = composite_task.steps[1]
    changed = DifferentOptionsTask(
        assets=step.task.assets, role_bindings=step.role_bindings
    )
    task = CompositeTask(
        params=composite_task.params,
        steps=(composite_task.steps[0], replace(step, task=changed)),
    )
    with pytest.raises(ValueError, match="/object"):
        task.get_observation_cfg()


def test_affordance_explicit_close_default_zero_keeps_exact_candidate(
    drawer_task_assets,
):
    from robo_orchard_sim.orchard_env.task_templates.articulated import (
        affordance_task,
    )

    target = TargetRef("objects/drawer", "upper drawer", "close")
    task = affordance_task.AffordanceTask(
        assets=drawer_task_assets, role_bindings={"primary": target}
    )
    assert task.get_role_candidates("primary") == [target]


def test_affordance_default_candidates_preserve_default_state_filter(
    drawer_task_assets,
):
    from robo_orchard_sim.orchard_env.task_templates.articulated import (
        affordance_task,
    )

    task = affordance_task.AffordanceTask(assets=drawer_task_assets)
    assert {
        target.operation for target in task.get_role_candidates("primary")
    } == {"open"}


def test_affordance_explicit_second_asset_becomes_primary(drawer_task_assets):
    from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets
    from robo_orchard_sim.orchard_env.task_templates.articulated import (
        affordance_task,
    )

    drawer = drawer_task_assets.by_role("primary")[0]
    other = drawer.model_copy(update={"name": "other"})
    task = affordance_task.AffordanceTask(
        assets=TaskAssets(role_candidates={"primary": [other, drawer]}),
        role_bindings={
            "primary": TargetRef("objects/drawer", "upper drawer", "close")
        },
    )
    assert task.primary.scene_name == "objects/drawer"


def test_place_a2b_part_target_returns_outcome_scope_entities(
    banana_drawer_task_assets,
):
    from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
        PlaceA2BTask,
    )
    from robo_orchard_sim.task_components.validators.physical_entity import (
        SceneBodyKey,
    )

    task = PlaceA2BTask(
        assets=banana_drawer_task_assets,
        role_bindings={
            "pick": TargetRef("objects/banana"),
            "place": TargetRef("objects/drawer", "upper drawer"),
        },
    )
    assert task.get_role_scene_entities("place") == [
        SceneBodyKey("objects/drawer", "desktop_drawer_2")
    ]


@pytest.mark.parametrize(
    "place",
    [
        TargetRef("objects/drawer"),
        TargetRef("objects/drawer", "upper drawer", "open"),
        TargetRef("objects/drawer", "missing"),
    ],
)
def test_place_a2b_invalid_part_binding_raises_value_error(
    banana_drawer_task_assets, place
):
    from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
        PlaceA2BTask,
    )

    with pytest.raises(ValueError):
        PlaceA2BTask(
            assets=banana_drawer_task_assets,
            role_bindings={
                "pick": TargetRef("objects/banana"),
                "place": place,
            },
        )


def test_place_definition_custom_filter_mismatch_raises_value_error(
    banana_drawer_task_assets, generated_scene_case, tmp_path
):
    from robo_orchard_sim.benchmark.manipulation.place_a2b import (
        PlaceA2BTaskDefinition,
    )

    path = tmp_path / "leaf.yaml"
    path.write_text(
        yaml.safe_dump(
            {"asset_configs": {"pick": {"filter": {"category": "apple"}}}}
        )
    )
    with pytest.raises(ValueError, match="pick"):
        PlaceA2BTaskDefinition.validate_explicit_assets(
            assets=banana_drawer_task_assets,
            registry=generated_scene_case.registry,
            role_bindings={
                "pick": TargetRef("objects/banana"),
                "place": TargetRef("objects/drawer", "upper drawer"),
            },
            config_path=str(path),
        )


def test_place_definition_custom_params_noncontainer_receiver_is_rejected(
    generated_scene_case, tmp_path
):
    from robo_orchard_sim.benchmark.manipulation.place_a2b import (
        PlaceA2BTaskDefinition,
    )
    from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets

    registry = generated_scene_case.registry
    meta = registry.get_meta("test-banana")
    assets = TaskAssets(
        role_candidates={
            "pick": [registry.build_spec(meta, name="banana", role="pick")],
            "place": [
                registry.build_spec(meta, name="receiver", role="place")
            ],
        }
    )
    path = tmp_path / "leaf.yaml"
    path.write_text(yaml.safe_dump({"task": {"params": {}}}))
    with pytest.raises(ValueError, match="place"):
        PlaceA2BTaskDefinition.validate_explicit_assets(
            assets=assets,
            registry=registry,
            role_bindings={
                "pick": TargetRef("objects/banana"),
                "place": TargetRef("objects/receiver"),
            },
            config_path=str(path),
        )


def test_place_definition_custom_params_drawer_receiver_preserves_exemption(
    banana_drawer_task_assets, generated_scene_case, tmp_path
):
    from robo_orchard_sim.benchmark.manipulation.place_a2b import (
        PlaceA2BTaskDefinition,
    )

    path = tmp_path / "leaf.yaml"
    path.write_text(yaml.safe_dump({"task": {"params": {}}}))
    PlaceA2BTaskDefinition.validate_explicit_assets(
        assets=banana_drawer_task_assets,
        registry=generated_scene_case.registry,
        role_bindings={
            "pick": TargetRef("objects/banana"),
            "place": TargetRef("objects/drawer", "upper drawer"),
        },
        config_path=str(path),
    )


def test_composite_runtime_drawer_motion_updates_original_within_xy_metric(
    generated_drawer_env,
):
    from robo_orchard_sim.task_components.role_registry import (
        RoleRegistry,
        TargetRef,
    )
    from robo_orchard_sim.task_components.validators.checkers import (
        WithinXYChecker,
    )
    from robo_orchard_sim.task_components.validators.context import (
        ValidatorContext,
    )
    from robo_orchard_sim.task_components.validators.physical_entity import (
        entity_position,
        resolve_bound_outcome_body,
    )
    from robo_orchard_sim.task_components.validators.role_scope import (
        RoleScope,
    )

    env, _ = generated_drawer_env
    env.reset(seed=0)
    registry = RoleRegistry()
    target = TargetRef("objects/drawer", "upper drawer")
    registry.bind_one(0, "pick", TargetRef("objects/banana"))
    registry.bind_one(0, "place", target)
    context = ValidatorContext(robot=None, role_registry=registry)
    body = resolve_bound_outcome_body(env, target)
    scope = RoleScope.from_role_members(
        {"pick": ["objects/banana"], "place": [body]}
    )
    banana = env.scene["objects/banana"]
    state = banana.data.root_state_w.clone()
    state[:, :3] = entity_position(env, body, 0)
    state[:, 2] += 0.3
    state[:, 7:] = 0
    banana.write_root_state_to_sim(state)
    env.scene.update(env.physics_dt)
    checker = WithinXYChecker("pick", "place")
    before = checker.evaluate(env, context, scope).binary["within_xy"][
        ("objects/banana", body)
    ]
    drawer = env.scene["objects/drawer"]
    positions = drawer.data.joint_pos.clone()
    joint_id = drawer.joint_names.index("desktop_drawer_2_joint")
    positions[:, joint_id] = 0.36
    drawer.write_joint_state_to_sim(positions, torch.zeros_like(positions))
    drawer.set_joint_position_target(positions)
    env.scene.update(env.physics_dt)
    after = checker.evaluate(env, context, scope).binary["within_xy"][
        ("objects/banana", body)
    ]
    assert (before, after) == (True, False)
