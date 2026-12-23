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

"""Unit tests for Stage 2: pick_category & spatial_directions OR/NOT."""

from __future__ import annotations
import json
from types import SimpleNamespace

from robo_orchard_sim.ext.envs.managers.events.polar_reset import RegionCfg
from robo_orchard_sim.orchard_env.assets import RigidObjectSpec
from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets
from robo_orchard_sim.orchard_env.task_templates.pick_task import (
    PickTask,
    PickTaskParams,
)
from robo_orchard_sim.orchard_env.task_templates.spatial_task import (
    SpatialCandidate,
    SpatialPoseResetConfig,
    SpatialTask,
    SpatialTaskParams,
)
from robo_orchard_sim.task_components.instructions.base import (
    InstructionWrapper,
)
from robo_orchard_sim.task_components.logic_mode import (
    resolve_pick_category_episode,
    resolve_spatial_directions_episode,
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


def _obj(
    name: str,
    category: str,
    *,
    super_category: str = "fruits",
    caption_path: str | None = None,
    uuid: str | None = None,
) -> RigidObjectSpec:
    return RigidObjectSpec(
        name=name,
        usd_path=f"/tmp/{name}.usd",
        caption_path=caption_path,
        uuid=uuid or f"u-{name}",
        category=category,
        super_category=super_category,
    )


def test_pick_category_or_allows_cross_super_category_and_single_dual() -> (
    None
):
    specs = [
        _obj("apple_0", "apple", super_category="fruits"),
        _obj("sponge_0", "sponge", super_category="cleaning"),
        _obj("mug_0", "mug", super_category="tableware"),
    ]
    seen_counts = set()
    for seed in range(50):
        ep = resolve_pick_category_episode(
            logic_mode="or", specs=specs, seed=seed
        )
        assert len(ep.instruction_categories) == 2
        assert len(ep.valid_targets) in (1, 2)
        assert len(ep.excluded_targets) >= 1
        seen_counts.add(len(ep.valid_targets))
    assert seen_counts == {1, 2}


def test_pick_category_not_restricts_to_super_category() -> None:
    specs = [
        _obj("apple_0", "apple", super_category="fruits"),
        _obj("banana_0", "banana", super_category="fruits"),
        _obj("pear_0", "pear", super_category="fruits"),
        _obj("sponge_0", "sponge", super_category="cleaning"),
    ]
    ep = resolve_pick_category_episode(logic_mode="not", specs=specs, seed=5)
    assert ep.scope_name == "fruit"
    assert len(ep.valid_targets) == 2
    assert "sponge_0" not in ep.valid_targets
    assert "sponge_0" in ep.excluded_targets


def test_pick_category_task_renders_or_and_not_instructions() -> None:
    assets = TaskAssets(
        role_candidates={
            "pick": [_obj("apple_0", "apple", super_category="fruits")],
            "distractors": [
                _obj("banana_0", "banana", super_category="fruits"),
                _obj("sponge_0", "sponge", super_category="cleaning"),
            ],
        }
    )
    for mode, expected_token in (("or", " or "), ("not", "fruit that is not")):
        task = PickTask(
            assets,
            params=PickTaskParams(logic_mode=mode),
            instruction=InstructionWrapper(
                "pick_default",
                template_mode="fixed",
                actor_description_mode="raw",
            ),
        )
        registry = RoleRegistry(num_envs=1)
        registry.bind_one(0, "pick", TargetRef(task.pick_object.scene_name))
        ctx = ValidatorContext(robot=None, role_registry=registry)
        actors = task.build_instruction_context(
            SimpleNamespace(scene={}),
            actor_description_seed=4,
            context=ctx,
        )
        rendered = task.instruction.render(actors=actors)
        assert expected_token in rendered
        bound = tuple(
            ref.scene_name for ref in registry.resolve_many("pick", env_idx=0)
        )
        assert bound == task.valid_logic_targets


def _write_caption(path, *, uuid: str, raw: str) -> None:
    path.write_text(
        json.dumps({"uuid": uuid, "raw": raw, "seen": [raw]}),
        encoding="utf-8",
    )


def _spatial_directions_task(
    tmp_path, *, logic_mode: str | None
) -> tuple[SpatialTask, dict]:
    bottle_cap = tmp_path / "bottle.json"
    box_cap = tmp_path / "box.json"
    _write_caption(bottle_cap, uuid="u-bottle", raw="bottle")
    _write_caption(box_cap, uuid="u-box", raw="box")

    specs = {
        "pick_front": _obj(
            "pick_front",
            "bottle",
            caption_path=str(bottle_cap),
            uuid="u-bottle",
        ),
        "pick_left": _obj(
            "pick_left",
            "bottle",
            caption_path=str(bottle_cap),
            uuid="u-bottle",
        ),
        "pick_behind": _obj(
            "pick_behind",
            "bottle",
            caption_path=str(bottle_cap),
            uuid="u-bottle",
        ),
        "pick_right": _obj(
            "pick_right",
            "bottle",
            caption_path=str(bottle_cap),
            uuid="u-bottle",
        ),
        "ref": _obj("ref", "box", caption_path=str(box_cap), uuid="u-box"),
    }
    assets = TaskAssets(role_candidates={k: [v] for k, v in specs.items()})
    params = SpatialTaskParams(
        logic_mode=logic_mode,
        pose_reset=SpatialPoseResetConfig(
            anchor_range=RegionCfg(x=(0.45, 0.60), y=(-0.08, 0.08)),
            workspace=RegionCfg(x=(0.25, 0.80), y=(-0.40, 0.40)),
            candidates={
                "pick_front": SpatialCandidate(
                    relation="front_of", axis=0, radius=(0.15, 0.4)
                ),
                "pick_left": SpatialCandidate(
                    relation="left_of", axis=90, radius=(0.15, 0.4)
                ),
                "pick_behind": SpatialCandidate(
                    relation="behind", axis=180, radius=(0.15, 0.4)
                ),
                "pick_right": SpatialCandidate(
                    relation="right_of", axis=270, radius=(0.15, 0.4)
                ),
            },
        ),
    )
    task = SpatialTask(
        assets,
        params=params,
        instruction=InstructionWrapper(
            "spatial_pick_default",
            template_mode="fixed",
            actor_description_mode="raw",
        ),
    )
    scene = {
        spec.scene_name: SimpleNamespace(cfg=spec.to_isaac_cfg())
        for spec in task.assets.flatten().values()
    }
    return task, scene


def test_spatial_directions_or_and_not_instruction_and_negative_scope(
    tmp_path,
) -> None:
    for mode, expected_valid_count, token in (
        ("or", 2, " or "),
        ("not", 3, "that is not"),
    ):
        task, scene = _spatial_directions_task(tmp_path, logic_mode=mode)
        registry = RoleRegistry(num_envs=1)
        registry.bind_one(0, "pick", TargetRef("pick_front"))
        ctx = ValidatorContext(robot=None, role_registry=registry)

        actors = task.build_instruction_context(
            SimpleNamespace(scene=scene),
            actor_description_seed=9,
            context=ctx,
        )
        rendered = task.instruction.render(actors=actors)
        assert token in rendered
        assert "bottle" in rendered
        assert "box" in rendered

        valid_refs = tuple(registry.resolve_many("pick", env_idx=0))
        assert len(valid_refs) == expected_valid_count
        assert all(ref.scene_name != "ref" for ref in valid_refs)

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


def test_rewrite_asset_configs_for_logic_mode_splits_not_distractors() -> None:
    from robo_orchard_sim.task_components.logic_mode import (
        rewrite_asset_configs_for_logic_mode,
    )

    base = {
        "pick": {
            "prim_name": "pick_object",
            "filter": {"tags": ["is_graspable"]},
        },
        "distractors": {
            "anchor": "pick",
            "differ": ["category"],
            "min_count": 1,
            "max_count": 5,
            "prim_name_prefix": "distractor",
            "filter": {"tags": ["is_graspable"], "super_category": "fruits"},
        },
    }
    # Direct mode leaves configs untouched
    assert (
        rewrite_asset_configs_for_logic_mode(
            base, logic_mode=None, scope_type="category"
        )
        == base
    )

    # NOT mode splits into 1-2 same-scope + 3-4 out-of-scope distractors
    rewritten = rewrite_asset_configs_for_logic_mode(
        base, logic_mode="not", scope_type="category"
    )
    assert "distractors" not in rewritten
    same = rewritten["distractors_same_scope"]
    out = rewritten["distractors_out_of_scope"]
    assert same["match"] == ["super_category"]
    assert same["differ"] == ["category"]
    assert (same["min_count"], same["max_count"]) == (1, 2)
    assert "super_category" in out["differ"]
    assert "domain" in out["differ"]
    assert (out["min_count"], out["max_count"]) == (1, 3)
    assert same["max_count"] + out["max_count"] == 5
    assert "super_category" not in out["filter"]
    assert "domain" not in out["filter"]


def test_spatial_directions_not_mixed_categories_limits_valid_to_one() -> None:
    from robo_orchard_sim.task_components.logic_mode import (
        rewrite_spatial_directions_asset_configs_for_not,
    )

    asset_cfgs = {
        "pick_front": {
            "filter": {"tags": ["has_interactive_poses"]},
            "split": "seen",
        },
        "pick_left": {"same_as": "pick_front"},
        "pick_behind": {"same_as": "pick_front"},
        "pick_right": {"same_as": "pick_front"},
        "ref": {"anchor": "pick_front", "differ": ["category"]},
    }
    rewritten = rewrite_spatial_directions_asset_configs_for_not(
        asset_cfgs, seed=42
    )
    same_slots = [
        k
        for k in rewritten
        if k.startswith("pick")
        and ("same_as" in rewritten[k] or k == "pick_front")
    ]
    diff_slots = [
        k
        for k in rewritten
        if k.startswith("pick") and rewritten[k].get("differ") == ["category"]
    ]
    assert len(same_slots) == 2
    assert len(diff_slots) == 2

    ep = resolve_spatial_directions_episode(
        logic_mode="not",
        relation_by_scene_name={
            "objects/pick_front": "front_of",
            "objects/pick_left": "left_of",
            "objects/pick_behind": "behind",
            "objects/pick_right": "right_of",
        },
        category_by_scene_name={
            "objects/pick_front": "bottle",
            "objects/pick_behind": "bottle",
            "objects/pick_left": "cup",
            "objects/pick_right": "sponge",
        },
        seed=7,
    )
    assert len(ep.valid_targets) == 1
    assert len(ep.excluded_targets) == 3
    assert set(ep.valid_targets).issubset(
        {"objects/pick_front", "objects/pick_behind"}
    )
    assert "objects/pick_left" in ep.excluded_targets
    assert "objects/pick_right" in ep.excluded_targets
