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

"""Unit tests for Pick Color logic_mode (OR / NOT)."""

from __future__ import annotations
from types import SimpleNamespace

import pytest

from robo_orchard_sim.orchard_env.assets import RigidObjectSpec
from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets
from robo_orchard_sim.orchard_env.task_templates.pick_task import (
    PickTask,
    PickTaskParams,
)
from robo_orchard_sim.task_components.instructions.base import (
    InstructionWrapper,
)
from robo_orchard_sim.task_components.logic_mode import (
    resolve_pick_color_episode,
)
from robo_orchard_sim.task_components.role_registry import (
    RoleRegistry,
    TargetRef,
)
from robo_orchard_sim.task_components.validators.context import (
    ValidatorContext,
)
from robo_orchard_sim.task_components.validators.negative_scope import (
    NegativeScopeScene,
    build_negative_scope,
)


def _cup(name: str, color: str) -> RigidObjectSpec:
    return RigidObjectSpec(
        name=name,
        usd_path=f"/tmp/{name}.usd",
        uuid=f"u-{name}",
        category="cup",
        attributes={"color": (color,)},
    )


def _three_color_assets() -> TaskAssets:
    return TaskAssets(
        role_candidates={
            "pick": [_cup("red_cup", "red")],
            "distractors": [
                _cup("blue_cup", "blue"),
                _cup("green_cup", "green"),
            ],
        }
    )


def test_pick_color_logic_mode_rejects_non_color_attribute() -> None:
    with pytest.raises(ValueError, match="attribute_name='color'"):
        PickTask(
            _three_color_assets(),
            params=PickTaskParams(logic_mode="or"),
            instruction=InstructionWrapper(
                "pick_attribute",
                template_mode="fixed",
                actor_description_mode="raw",
                attribute_name="shape",
            ),
        )


def test_resolve_pick_color_or_covers_both_single_and_dual_present() -> None:
    specs = [
        _cup("red_cup", "red"),
        _cup("blue_cup", "blue"),
        _cup("green_cup", "green"),
    ]
    seen_counts = set()
    for seed in range(50):
        ep = resolve_pick_color_episode(
            logic_mode="or", specs=specs, seed=seed
        )
        assert ep.logic_mode == "or"
        assert len(ep.instruction_colors) == 2
        assert len(set(ep.instruction_colors)) == 2
        assert len(ep.valid_targets) in (1, 2)
        assert len(ep.excluded_targets) >= 1
        assert set(ep.valid_targets).isdisjoint(set(ep.excluded_targets))
        seen_counts.add(len(ep.valid_targets))
    assert seen_counts == {1, 2}


def test_resolve_pick_color_not_excludes_one_present_color() -> None:
    specs = [
        _cup("red_cup", "red"),
        _cup("blue_cup", "blue"),
        _cup("green_cup", "green"),
    ]
    ep = resolve_pick_color_episode(logic_mode="not", specs=specs, seed=7)
    assert ep.logic_mode == "not"
    assert len(ep.instruction_colors) == 1
    assert len(ep.excluded_targets) == 1
    assert len(ep.valid_targets) == 2
    assert set(ep.valid_targets).isdisjoint(set(ep.excluded_targets))


def test_pick_task_color_or_instruction_and_role_binding() -> None:
    task = PickTask(
        _three_color_assets(),
        params=PickTaskParams(logic_mode="or"),
        instruction=InstructionWrapper(
            "pick_attribute",
            template_mode="fixed",
            actor_description_mode="raw",
            attribute_name="color",
        ),
    )
    registry = RoleRegistry(num_envs=1)
    registry.bind_one(0, "pick", TargetRef(task.pick_object.scene_name))
    ctx = ValidatorContext(robot=None, role_registry=registry)

    actors = task.build_instruction_context(
        SimpleNamespace(scene={}),
        actor_description_seed=3,
        context=ctx,
    )
    rendered = task.instruction.render(actors=actors)
    assert " or " in rendered
    assert "cup" in rendered
    bound = [
        ref.scene_name for ref in registry.resolve_many("pick", env_idx=0)
    ]
    assert tuple(bound) == task.valid_logic_targets


def test_pick_task_color_not_instruction_and_negative_scope() -> None:
    task = PickTask(
        _three_color_assets(),
        params=PickTaskParams(logic_mode="not"),
        instruction=InstructionWrapper(
            "pick_attribute",
            template_mode="fixed",
            actor_description_mode="raw",
            attribute_name="color",
        ),
    )
    registry = RoleRegistry(num_envs=1)
    registry.bind_one(0, "pick", TargetRef(task.pick_object.scene_name))
    ctx = ValidatorContext(robot=None, role_registry=registry)

    actors = task.build_instruction_context(
        SimpleNamespace(scene={}),
        actor_description_seed=11,
        context=ctx,
    )
    rendered = task.instruction.render(actors=actors)
    assert "not " in rendered
    assert "cup" in rendered

    valid_refs = tuple(registry.resolve_many("pick", env_idx=0))
    assert len(valid_refs) == 2

    scope = build_negative_scope(
        scene=NegativeScopeScene(
            object_specs=None, registry=None, runtime_scene=None
        ),
        steps=[(task, {"pick": valid_refs})],
        standalone=True,
    )
    assert scope is not None
    assert scope.permissions[0] is not None
    assert scope.permissions[0].lift_roots == task.valid_logic_targets
    assert len(scope.lift_roots) == 3


@pytest.mark.parametrize("logic_mode", ["or", "not"])
def test_pick_color_logic_duplicate_single_color_objects_matches_instruction(
    logic_mode,
):
    specs = [
        _cup("blue_cup", "blue"),
        _cup("red_cup_1", "red"),
        _cup("red_cup_2", "red"),
    ]
    for seed in range(20):
        episode = resolve_pick_color_episode(
            logic_mode=logic_mode, specs=specs, seed=seed
        )
        expected = {
            spec.scene_name
            for spec in specs
            if (spec.attributes["color"][0] in episode.instruction_colors)
            == (logic_mode == "or")
        }
        assert set(episode.valid_targets) == expected
