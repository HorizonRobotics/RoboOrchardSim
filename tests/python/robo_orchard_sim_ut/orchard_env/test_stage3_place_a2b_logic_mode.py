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

"""Unit tests for Stage 3: place_a2b OR/NOT with logic_role pick | place."""

from __future__ import annotations
import json
from types import SimpleNamespace

from robo_orchard_sim.orchard_env.assets import RigidObjectSpec
from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets
from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
    PlaceA2BTask,
    PlaceA2BTaskParams,
)
from robo_orchard_sim.task_components.instructions.base import (
    InstructionWrapper,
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


def _write_caption(path, *, uuid: str, raw: str) -> None:
    path.write_text(
        json.dumps({"uuid": uuid, "raw": raw, "seen": [raw]}),
        encoding="utf-8",
    )


def _obj(
    name: str,
    category: str,
    *,
    super_category: str = "fruits",
    caption_path: str | None = None,
    tags: tuple[str, ...] = (),
) -> RigidObjectSpec:
    return RigidObjectSpec(
        name=name,
        usd_path=f"/tmp/{name}.usd",
        caption_path=caption_path,
        uuid=f"u-{name}",
        category=category,
        super_category=super_category,
        asset_tags=tags,
    )


def _make_pnp_task(tmp_path, *, logic_mode: str, logic_role: str):
    apple_cap = tmp_path / "apple.json"
    bowl_cap = tmp_path / "bowl.json"
    _write_caption(apple_cap, uuid="u-apple_0", raw="apple")
    _write_caption(bowl_cap, uuid="u-bowl_0", raw="bowl")

    assets = TaskAssets(
        role_candidates={
            "pick": [_obj("apple_0", "apple", caption_path=str(apple_cap))],
            "distractors_pick": [
                _obj("banana_0", "banana"),
                _obj("pear_0", "pear"),
                _obj("sponge_0", "sponge", super_category="cleaning"),
            ],
            "place": [
                _obj(
                    "bowl_0",
                    "bowl",
                    super_category="containers",
                    caption_path=str(bowl_cap),
                    tags=("is_container",),
                )
            ],
            "distractors_place": [
                _obj(
                    "plate_0",
                    "plate",
                    super_category="containers",
                    tags=("is_container",),
                ),
                _obj(
                    "basket_0",
                    "basket",
                    super_category="containers",
                    tags=("is_container",),
                ),
            ],
        }
    )
    task = PlaceA2BTask(
        assets,
        params=PlaceA2BTaskParams(
            logic_mode=logic_mode, logic_role=logic_role
        ),
        instruction=InstructionWrapper(
            "place_a2b_default",
            template_mode="fixed",
            actor_description_mode="raw",
        ),
    )
    scene = {
        spec.scene_name: SimpleNamespace(cfg=spec.to_isaac_cfg())
        for spec in task.assets.flatten().values()
    }
    return task, scene


def test_place_a2b_pick_or_and_not_with_negative_scope(tmp_path) -> None:
    for mode, expected_token in (("or", " or "), ("not", "fruit that is not")):
        task, scene = _make_pnp_task(
            tmp_path, logic_mode=mode, logic_role="pick"
        )
        registry = RoleRegistry(num_envs=1)
        registry.bind_one(0, "pick", TargetRef(task.pick_object.scene_name))
        registry.bind_one(0, "place", TargetRef(task.place_object.scene_name))
        ctx = ValidatorContext(robot=None, role_registry=registry)

        actors = task.build_instruction_context(
            SimpleNamespace(scene=scene),
            actor_description_seed=7,
            context=ctx,
        )
        rendered = task.instruction.render(actors=actors)
        assert expected_token in rendered
        assert "bowl" in rendered

        pick_refs = tuple(registry.resolve_many("pick", env_idx=0))
        place_refs = tuple(registry.resolve_many("place", env_idx=0))
        assert len(place_refs) == 1
        assert len(pick_refs) >= 1

        scope = build_negative_scope(
            scene=NegativeScopeScene(
                object_specs=None, registry=None, runtime_scene=None
            ),
            steps=[(task, {"pick": pick_refs, "place": place_refs})],
            standalone=True,
        )
        assert scope is not None
        assert scope.permissions[0] is not None
        assert scope.permissions[0].lift_roots == task.valid_logic_picks
        assert scope.permissions[0].place_pairs == tuple(
            (p, d)
            for p in task.valid_logic_picks
            for d in task.valid_logic_places
        )


def test_place_a2b_place_or_and_not_with_negative_scope(tmp_path) -> None:
    for mode, expected_token in (
        ("or", " or "),
        ("not", "container that is not"),
    ):
        task, scene = _make_pnp_task(
            tmp_path, logic_mode=mode, logic_role="place"
        )
        registry = RoleRegistry(num_envs=1)
        registry.bind_one(0, "pick", TargetRef(task.pick_object.scene_name))
        registry.bind_one(0, "place", TargetRef(task.place_object.scene_name))
        ctx = ValidatorContext(robot=None, role_registry=registry)

        actors = task.build_instruction_context(
            SimpleNamespace(scene=scene),
            actor_description_seed=12,
            context=ctx,
        )
        rendered = task.instruction.render(actors=actors)
        assert expected_token in rendered
        assert "apple" in rendered

        pick_refs = tuple(registry.resolve_many("pick", env_idx=0))
        place_refs = tuple(registry.resolve_many("place", env_idx=0))
        assert len(pick_refs) == 1
        assert len(place_refs) >= 1

        scope = build_negative_scope(
            scene=NegativeScopeScene(
                object_specs=None, registry=None, runtime_scene=None
            ),
            steps=[(task, {"pick": pick_refs, "place": place_refs})],
            standalone=True,
        )
        assert scope is not None
        assert scope.permissions[0] is not None
        assert scope.permissions[0].lift_roots == task.valid_logic_picks
        assert scope.permissions[0].place_pairs == tuple(
            (p, d)
            for p in task.valid_logic_picks
            for d in task.valid_logic_places
        )


def test_place_a2b_pick_not_split_groups_included_in_role_scope(
    tmp_path,
) -> None:
    """Split NOT groups must be visible to RoleScope and scoring."""
    from robo_orchard_sim.task_components.validators.role_scope import (
        RoleScope,
    )

    apple_cap = tmp_path / "apple.json"
    bowl_cap = tmp_path / "bowl.json"
    _write_caption(apple_cap, uuid="u-apple_0", raw="apple")
    _write_caption(bowl_cap, uuid="u-bowl_0", raw="bowl")

    assets = TaskAssets(
        role_candidates={
            "pick": [_obj("apple_0", "apple", caption_path=str(apple_cap))],
            "distractors_pick_same_scope": [_obj("banana_0", "banana")],
            "distractors_pick_out_of_scope": [
                _obj("sponge_0", "sponge", super_category="cleaning")
            ],
            "place": [
                _obj(
                    "bowl_0",
                    "bowl",
                    super_category="containers",
                    caption_path=str(bowl_cap),
                    tags=("is_container",),
                )
            ],
            "distractors_place": [
                _obj(
                    "plate_0",
                    "plate",
                    super_category="containers",
                    tags=("is_container",),
                )
            ],
        }
    )
    task = PlaceA2BTask(
        assets,
        params=PlaceA2BTaskParams(logic_mode="not", logic_role="pick"),
        instruction=InstructionWrapper(
            "place_a2b_default",
            template_mode="fixed",
            actor_description_mode="raw",
        ),
    )
    scene = {
        spec.scene_name: SimpleNamespace(cfg=spec.to_isaac_cfg())
        for spec in task.assets.flatten().values()
    }
    role_scope = RoleScope.from_task(task)
    assert "objects/banana_0" in role_scope.entities_for_role("pick")
    assert "objects/sponge_0" in role_scope.entities_for_role("pick")

    chosen_seed = None
    for seed in range(50):
        ep = task.resolve_logic_episode(seed=seed)
        if ep.valid_picks == ("objects/banana_0",):
            chosen_seed = seed
            break
    assert chosen_seed is not None

    registry = RoleRegistry(num_envs=1)
    registry.bind_one(0, "pick", TargetRef(task.pick_object.scene_name))
    registry.bind_one(0, "place", TargetRef(task.place_object.scene_name))
    ctx = ValidatorContext(robot=None, role_registry=registry)
    task.build_instruction_context(
        SimpleNamespace(scene=scene),
        actor_description_seed=chosen_seed,
        context=ctx,
    )
    assert tuple(r.scene_name for r in registry.resolve_many("pick", 0)) == (
        "objects/banana_0",
    )
    assert ("objects/banana_0", "objects/bowl_0") in role_scope.relation_pairs(
        "pick", "place"
    )
