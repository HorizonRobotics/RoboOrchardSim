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

"""Prepare scene-wide rigid manipulation candidates and step permissions."""

from __future__ import annotations
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from robo_orchard_sim.task_components.role_registry import TargetRef

if TYPE_CHECKING:
    from robo_orchard_sim.asset_manager.registry import AssetRegistry
    from robo_orchard_sim.ext.models.scenes.interactive_scene import (
        InteractiveScene,
    )
    from robo_orchard_sim.orchard_env.assets import ObjectSpec, RigidObjectSpec
    from robo_orchard_sim.orchard_env.scene.scene_base import SceneBase
    from robo_orchard_sim.orchard_env.task_templates.task_base import TaskBase


@dataclass(frozen=True, slots=True)
class NegativeScopeScene:
    """The evaluator registry and the generated scene inventory, if any.

    Ordinary scenes leave object_specs unset: their task owns the objects.
    At evaluation time supply the live scene to verify physical body mappings
    and exclude kinematic roots from lifting. No USD hierarchy is traversed.
    """

    registry: AssetRegistry | None
    object_specs: Mapping[str, ObjectSpec] | None = None
    runtime_scene: InteractiveScene | None = None

    @classmethod
    def from_scene(
        cls,
        scene: SceneBase,
        *,
        registry: AssetRegistry,
        runtime_scene: InteractiveScene | None = None,
    ) -> NegativeScopeScene:
        """Pair a scene provider with the registry already used to build it."""
        return cls(
            registry, getattr(scene, "object_specs", None), runtime_scene
        )


@dataclass(frozen=True, slots=True)
class OperationPermissions:
    """Operations allowed by one bound rigid pick or PnP task."""

    lift_roots: tuple[str, ...]
    place_pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class NegativeScope:
    """Stable scene names, with one permission entry per selected step."""

    lift_roots: tuple[str, ...]
    containers: tuple[str, ...]
    permissions: tuple[OperationPermissions | None, ...]


def _rigid_spec(
    specs: Mapping[str, ObjectSpec], name: str, where: str
) -> RigidObjectSpec | None:
    from robo_orchard_sim.orchard_env.assets import (
        ArticulationSpec,
        RigidObjectSpec,
    )

    spec = specs.get(name)
    if spec is None:
        raise ValueError(f"{where}: no registered root for {name!r}")
    if not isinstance(spec, (RigidObjectSpec, ArticulationSpec)):
        raise ValueError(f"{where}: unknown asset type for {name!r}")
    if spec.scene_name != name:
        raise ValueError(f"{where}: root {name!r} maps to {spec.scene_name!r}")
    return spec if isinstance(spec, RigidObjectSpec) else None


def _bound_rigids(
    specs: Mapping[str, ObjectSpec],
    bindings: Mapping[str, TargetRef | Sequence[TargetRef]],
    role: str,
    where: str,
) -> tuple[str, ...]:
    target = bindings.get(role)
    if isinstance(target, TargetRef):
        targets = (target,)
    elif (
        isinstance(target, Sequence)
        and target
        and all(isinstance(item, TargetRef) for item in target)
    ):
        targets = tuple(target)
    else:
        raise ValueError(f"{where}: expected TargetRef(s) for {role!r}")
    names: list[str] = []
    for item in targets:
        spec = _rigid_spec(specs, item.scene_name, f"{where} {role}")
        if spec is None:
            continue
        if item.semantic_name is not None or item.placement_region is not None:
            raise ValueError(
                f"{where}: {role} is not a whole rigid root: {item}"
            )
        names.append(spec.scene_name)
    return tuple(dict.fromkeys(names))


def _bound_rigid(
    specs: Mapping[str, ObjectSpec],
    bindings: Mapping[str, TargetRef | Sequence[TargetRef]],
    role: str,
    where: str,
) -> str | None:
    names = _bound_rigids(specs, bindings, role, where)
    return names[0] if names else None


def _can_lift(runtime_scene: InteractiveScene | None, name: str) -> bool:
    from robo_orchard_sim.task_components.validators.physical_entity import (
        resolve_rigid_body_prim_path,
    )

    if runtime_scene is None:
        return True
    body = runtime_scene.rigid_objects.get(name)
    if body is None:
        raise ValueError(f"No runtime rigid body registered for {name!r}")
    path = resolve_rigid_body_prim_path(body, env_idx=0)
    prim = runtime_scene.stage.GetPrimAtPath(path)
    enabled = prim.GetAttribute("physics:rigidBodyEnabled") if prim else None
    if not enabled:
        raise ValueError(f"No rigid body prim for {name!r} at {path}")
    return bool(enabled.Get()) and not (
        prim.GetAttribute("physics:kinematicEnabled").Get()
    )


def build_negative_scope(
    *,
    scene: NegativeScopeScene,
    steps: Sequence[tuple[TaskBase, Mapping[str, TargetRef]]],
    standalone: bool = False,
) -> NegativeScope | None:
    """Build the candidate domain without rebinding or sampling any role."""
    from robo_orchard_sim.asset_manager.registry import UnknownAssetError
    from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
        PICK_ROLE,
        PLACE_ROLE,
        PlaceA2BTask,
    )

    permissions: list[OperationPermissions | None] = [None] * len(steps)
    declared: set[str] = set()
    ordinary_specs: dict[str, ObjectSpec] = {}
    for index, (task, bindings) in enumerate(steps):
        is_pnp = isinstance(task, PlaceA2BTask)
        pick_rubric = (
            getattr(task, "rigid_pick_rubric", None)
            if not is_pnp and standalone and len(steps) == 1
            else None
        )
        if not is_pnp and (pick_rubric is None or pick_rubric() is None):
            continue
        specs = scene.object_specs
        if specs is None:
            specs = task.assets.flatten()
            ordinary_specs.update(specs)
        task_kind = "PnP" if is_pnp else "Pick"
        where = f"{task_kind} step {index + 1}"
        picks = _bound_rigids(specs, bindings, PICK_ROLE, where)
        if not is_pnp:
            if not picks:
                raise ValueError(f"{where}: pick must be a rigid root")
            permissions[index] = OperationPermissions(picks, ())
            continue
        places = _bound_rigids(specs, bindings, PLACE_ROLE, where)
        if not picks or not places:
            continue
        pairs = tuple((p, d) for p in picks for d in places)
        permissions[index] = OperationPermissions(picks, pairs)
        declared.update(places)
        for role in (PLACE_ROLE, "distractors_place"):
            for candidate in task.assets.by_role(role):
                name = candidate.scene_name
                if _rigid_spec(specs, name, f"{where} {role}") is not None:
                    declared.add(name)

    if not any(permission is not None for permission in permissions):
        return None

    has_placement = bool(declared)
    inventory = (
        ordinary_specs if scene.object_specs is None else scene.object_specs
    )
    roots = []
    for name in sorted(inventory):
        spec = _rigid_spec(inventory, name, "PnP inventory")
        if spec is None:
            continue
        if _can_lift(scene.runtime_scene, name):
            roots.append(name)
        if not has_placement or name in declared:
            continue
        tags = spec.asset_tags
        if tags is None:
            if scene.registry is None or not spec.uuid:
                raise ValueError(f"Cannot resolve asset tags for {name!r}")
            try:
                tags = scene.registry.get_meta(spec.uuid).tags
            except (KeyError, UnknownAssetError) as error:
                raise ValueError(
                    f"Cannot resolve asset tags for {name!r} "
                    f"(UUID {spec.uuid!r})"
                ) from error
        if "is_container" in tags:
            declared.add(name)
    liftable = set(roots)
    for index, permission in enumerate(permissions):
        if permission is None:
            continue
        for root_name in permission.lift_roots:
            if root_name not in liftable:
                task_kind = "PnP" if permission.place_pairs else "Pick"
                raise ValueError(
                    f"{task_kind} step {index + 1}: pick root "
                    f"{root_name!r} is fixed"
                )
    return NegativeScope(
        tuple(roots), tuple(sorted(declared)), tuple(permissions)
    )
