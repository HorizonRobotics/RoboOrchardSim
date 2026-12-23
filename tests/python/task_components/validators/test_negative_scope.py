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

"""Scope preparation against the scene/registry boundary, without Isaac."""

import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from robo_orchard_sim.asset_manager.registry.spec_builders import (
    build_rigid_object_spec,
)
from robo_orchard_sim.asset_manager.resolver import AssetResolver
from robo_orchard_sim.task_components.role_registry import TargetRef
from robo_orchard_sim.task_components.validators.negative_scope import (
    NegativeScope,
    NegativeScopeScene,
    OperationPermissions,
    build_negative_scope,
)


@dataclass(frozen=True)
class _Rigid:
    scene_name: str
    uuid: str | None
    asset_tags: tuple[str, ...] | None = None


@dataclass(frozen=True)
class _Articulation:
    scene_name: str


class _PlaceTask:
    def __init__(self, **groups):
        self.assets = SimpleNamespace(
            by_role=lambda role: groups.get(role, []),
            flatten=lambda: {
                spec.scene_name: spec
                for specs in groups.values()
                for spec in specs
            },
        )


class _PickTask:
    def __init__(self, **groups):
        self.assets = _PlaceTask(**groups).assets

    def rigid_pick_rubric(self):
        return object()


@pytest.fixture(autouse=True)
def isaac_types(monkeypatch):
    prefix = "robo_orchard_sim.orchard_env"
    monkeypatch.setitem(
        sys.modules,
        f"{prefix}.assets",
        SimpleNamespace(
            RigidObjectSpec=_Rigid, ArticulationSpec=_Articulation
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        f"{prefix}.task_templates.place_a2b_task",
        SimpleNamespace(
            PlaceA2BTask=_PlaceTask, PICK_ROLE="pick", PLACE_ROLE="place"
        ),
    )


APPLE = _Rigid("objects/apple", "apple")
BLOCK = _Rigid("objects/block", "block")
RED = _Rigid("objects/red", "bowl")
BLUE = _Rigid("objects/blue", "blue")
DRAWER = _Articulation("objects/drawer")


def _bindings(pick=APPLE, place=RED):
    return {
        "pick": TargetRef(pick.scene_name),
        "place": TargetRef(place.scene_name),
    }


def _scene(*specs, tagged=(), generated=True, runtime_scene=None):
    entries = {
        spec.uuid: SimpleNamespace(
            tags={"is_container"} if spec.uuid in tagged else set()
        )
        for spec in specs
        if isinstance(spec, _Rigid) and spec.uuid
    }
    provider = (
        SimpleNamespace(object_specs={spec.scene_name: spec for spec in specs})
        if generated
        else SimpleNamespace()
    )
    return NegativeScopeScene.from_scene(
        provider,
        registry=SimpleNamespace(get_meta=entries.__getitem__),
        runtime_scene=runtime_scene,
    )


@pytest.mark.parametrize(
    ("generated", "tagged", "declaration"),
    [
        (False, False, None),
        (False, False, "distractors_place"),
        (True, False, "place"),
        (True, True, None),
    ],
    ids=["non-container", "distractor-receiver", "declared", "tagged"],
)
def test_scope_container_tags_and_roles_select_eligible_targets(
    generated, tagged, declaration
):
    groups = {"pick": [APPLE], "place": [RED]}
    if declaration:
        groups.setdefault(declaration, []).append(BLUE)
    if not generated:
        groups["distractors_pick"] = [BLOCK, BLUE]
    scene = _scene(
        APPLE,
        RED,
        BLUE,
        BLOCK,
        tagged=("blue",) if tagged else (),
        generated=generated,
    )
    scope = build_negative_scope(
        scene=scene, steps=[(_PlaceTask(**groups), _bindings())]
    )

    assert sorted(scope.lift_roots) == sorted(
        spec.scene_name for spec in (APPLE, BLOCK, BLUE, RED)
    )
    expected = (
        [RED.scene_name, BLUE.scene_name]
        if declaration or tagged
        else [RED.scene_name]
    )
    assert sorted(scope.containers) == sorted(expected)
    assert scope.permissions == (
        OperationPermissions(
            (APPLE.scene_name,), ((APPLE.scene_name, RED.scene_name),)
        ),
    )


def test_scope_mixed_queue_excludes_non_rigid_steps():
    clone = _Rigid("objects/red_clone", RED.uuid)
    other = _Rigid("objects/not_declared_by_rigid_step", "other")
    scene = _scene(APPLE, BLOCK, RED, clone, other, DRAWER)
    first = _PlaceTask(pick=[APPLE], place=[RED, DRAWER])
    last = _PlaceTask(pick=[BLOCK], place=[clone])
    skipped = _PlaceTask(pick=[APPLE], place=[DRAWER, other])
    bindings = _bindings(place=DRAWER)
    bindings["place"] = TargetRef(
        DRAWER.scene_name, semantic_name="top drawer"
    )
    steps = [
        (object(), {}),
        (first, _bindings()),
        (skipped, bindings),
        (last, _bindings(BLOCK, clone)),
    ]

    scope = build_negative_scope(scene=scene, steps=steps)

    assert scope.permissions == (
        None,
        OperationPermissions(
            (APPLE.scene_name,), ((APPLE.scene_name, RED.scene_name),)
        ),
        None,
        OperationPermissions(
            (BLOCK.scene_name,), ((BLOCK.scene_name, clone.scene_name),)
        ),
    )
    assert sorted(scope.containers) == sorted(
        [RED.scene_name, clone.scene_name]
    )
    assert DRAWER.scene_name not in scope.lift_roots


@pytest.mark.parametrize(
    "steps",
    [
        [],
        [(object(), {})],
        [(_PlaceTask(), _bindings(place=DRAWER))],
        [(_PlaceTask(), _bindings(pick=DRAWER)), (object(), {})],
    ],
)
def test_scope_no_applicable_steps_returns_none_without_metadata(steps):
    scene = NegativeScopeScene(
        registry=None,
        object_specs={spec.scene_name: spec for spec in (APPLE, RED, DRAWER)},
    )
    assert build_negative_scope(scene=scene, steps=steps) is None


def _runtime(*specs, fixed=()):
    bodies = {}
    prims = {}
    for spec in specs:
        path = f"/World/{spec.scene_name}/body"
        bodies[spec.scene_name] = SimpleNamespace(
            root_physx_view=SimpleNamespace(prim_paths=[path])
        )
        values = {
            "physics:rigidBodyEnabled": True,
            "physics:kinematicEnabled": spec in fixed,
        }
        prims[path] = SimpleNamespace(
            GetAttribute=lambda key, values=values: SimpleNamespace(
                Get=lambda: values[key]
            )
        )
    return SimpleNamespace(
        rigid_objects=bodies, stage=SimpleNamespace(GetPrimAtPath=prims.get)
    )


@pytest.mark.parametrize("generated", [True, False])
def test_scope_pick_without_receivers_monitors_dynamic_roots(generated):
    clone = _Rigid("objects/apple_clone", APPLE.uuid)
    scene = NegativeScopeScene(
        registry=None,
        object_specs={
            spec.scene_name: spec for spec in (APPLE, clone, BLOCK, DRAWER)
        }
        if generated
        else None,
        runtime_scene=_runtime(APPLE, clone, BLOCK, fixed=[BLOCK]),
    )
    task = _PickTask(pick=[APPLE], distractors=[clone, BLOCK, DRAWER])
    scope = build_negative_scope(
        scene=scene,
        steps=[(task, {"pick": TargetRef(clone.scene_name)})],
        standalone=True,
    )
    assert scope == NegativeScope(
        (APPLE.scene_name, clone.scene_name),
        (),
        (OperationPermissions((clone.scene_name,), ()),),
    )


def test_scope_pick_fixed_bound_root_raises_value_error():
    task = _PickTask(pick=[APPLE])
    scene = NegativeScopeScene(
        registry=None, runtime_scene=_runtime(APPLE, fixed=[APPLE])
    )
    with pytest.raises(ValueError, match="Pick step 1.*apple.*is fixed"):
        build_negative_scope(
            scene=scene,
            steps=[(task, {"pick": TargetRef(APPLE.scene_name)})],
            standalone=True,
        )


def test_scope_fixed_receiver_excludes_lifting_not_placement():
    scene = _scene(APPLE, RED, runtime_scene=_runtime(APPLE, RED, fixed=[RED]))
    scope = build_negative_scope(
        scene=scene, steps=[(_PlaceTask(), _bindings())]
    )
    assert (scope.lift_roots, scope.containers) == (
        (APPLE.scene_name,),
        (RED.scene_name,),
    )


@pytest.mark.parametrize(
    ("bindings", "name"),
    [
        ({"pick": TargetRef(APPLE.scene_name)}, "place"),
        (_bindings(place=BLOCK), BLOCK.scene_name),
        (
            {
                **_bindings(),
                "place": TargetRef(RED.scene_name, placement_region="inside"),
            },
            RED.scene_name,
        ),
    ],
)
def test_scope_invalid_binding_raises_preparation_error(bindings, name):
    with pytest.raises(ValueError, match=rf"step 2.*{name}"):
        build_negative_scope(
            scene=_scene(APPLE, RED, DRAWER),
            steps=[(object(), {}), (_PlaceTask(), bindings)],
        )


@pytest.mark.parametrize("tags", [(), ("is_container",)])
def test_scope_unindexed_resolved_asset_uses_known_tags(tags):
    direct = _Rigid("objects/direct", "unindexed", tags)
    task = _PlaceTask(pick=[direct], place=[RED])
    scope = build_negative_scope(
        scene=_scene(RED, generated=False),
        steps=[(task, _bindings(pick=direct))],
    )

    assert (direct.scene_name in scope.lift_roots, scope.containers) == (
        True,
        (direct.scene_name, RED.scene_name) if tags else (RED.scene_name,),
    )


def test_scope_direct_usd_pick_remains_lift_candidate(isaac_types, tmp_path):
    class ResolvedRigid(_Rigid):
        def __init__(self, *, name, uuid, asset_tags=None, **properties):
            super().__init__(f"objects/{name}", uuid, asset_tags)

    assets = sys.modules["robo_orchard_sim.orchard_env.assets"]
    assets.RigidObjectSpec = ResolvedRigid

    def build_spec(meta, *, name, role):
        return build_rigid_object_spec(meta, name, role, {})

    resolver = AssetResolver(SimpleNamespace(build_spec=build_spec))
    resolved = resolver.resolve(
        {
            role: {
                "usd_path": str(tmp_path / f"{name}.usd"),
                "prim_name": name,
            }
            for role, name in (("pick", "direct"), ("place", "receiver"))
        }
    )
    pick, place = resolved["pick"], resolved["place"]
    task = _PlaceTask(pick=[pick], place=[place])
    scope = build_negative_scope(
        scene=NegativeScopeScene(registry=None),
        steps=[(task, _bindings(pick, place))],
    )

    assert (scope.lift_roots, scope.containers) == (
        ("objects/direct", "objects/receiver"),
        ("objects/receiver",),
    )


@pytest.mark.parametrize("uuid", [None, "unindexed"])
def test_scope_unresolved_rigid_metadata_reports_instance(uuid):
    unknown = _Rigid("objects/unknown", uuid)
    task = _PlaceTask(pick=[APPLE], place=[RED], clutter=[unknown])
    with pytest.raises(ValueError, match=unknown.scene_name):
        build_negative_scope(
            scene=_scene(APPLE, RED, generated=False),
            steps=[(task, _bindings())],
        )
