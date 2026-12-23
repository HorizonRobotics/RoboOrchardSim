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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations
from typing import TYPE_CHECKING

from robo_orchard_sim.benchmark.base import (
    TaskDefinition,
    build_embodiment,
)
from robo_orchard_sim.benchmark.registration import register_task

if TYPE_CHECKING:
    from robo_orchard_sim.asset_manager.resolver.asset_resolver import (
        AssetResolver,
    )
    from robo_orchard_sim.orchard_env.orchard_env import OrchardEnv


def require_rigid_instance(scene, name, *, label):
    """Resolve a named rigid root owned by the generated scene."""
    from robo_orchard_sim.orchard_env.assets import RigidObjectSpec

    spec = scene.object_specs.get(name)
    if spec is None:
        raise ValueError(f"Unknown {label}: {name!r}.")
    if not isinstance(spec, RigidObjectSpec):
        raise ValueError(f"{label.capitalize()} {name!r} must be rigid.")
    return spec


def bind_placement_assets(scene, registry, placements, *, task_name):
    """Bind fixed placement pairs without resampling scene objects."""
    from robo_orchard_sim.asset_manager.registry.types import AssetFilter
    from robo_orchard_sim.orchard_env.assets import TaskAssets
    from robo_orchard_sim.task_components.validators import unordered_placement

    role_names = {
        unordered_placement.ITEM_ROLE: tuple(goal.item for goal in placements),
        unordered_placement.RECEIVER_ROLE: tuple(
            dict.fromkeys(goal.receiver for goal in placements)
        ),
    }
    assets = TaskAssets(role_candidates={role: [] for role in role_names})
    container_filter = AssetFilter(tags=frozenset({"is_container"}))
    for role, names in role_names.items():
        for name in names:
            spec = require_rigid_instance(
                scene, name, label=f"{task_name} {role}"
            )
            if (
                role == unordered_placement.RECEIVER_ROLE
                and not container_filter.matches(registry.get_meta(spec.uuid))
            ):
                raise ValueError(
                    f"{task_name.capitalize()} receiver {name!r} lacks "
                    "is_container."
                )
            assets.role_candidates[role].append(spec)
    return assets


@register_task
class SortingTaskDefinition(TaskDefinition):
    """Bind an unordered sorting task to source-owned rigid assets."""

    namespace = "sorting"

    @classmethod
    def build(
        cls,
        resolver: AssetResolver | None = None,
        config_path: str | None = None,
    ) -> OrchardEnv:
        """Build the task without sampling or respawning scene objects."""
        if config_path is None:
            raise ValueError(
                f"{cls.namespace} requires config_path to a task YAML for a "
                "generated_usd scene; no default is provided"
            )
        if resolver is None:
            raise ValueError(f"{cls.namespace} requires an asset resolver")
        cfg = cls._load_config(config_path=config_path)
        if cfg.scene is None or cfg.scene.type != "generated_usd":
            raise ValueError(f"{cls.namespace} requires a generated_usd scene")
        if cfg.embodiment is None:
            raise ValueError(
                f"{cls.namespace} requires an explicit embodiment"
            )
        if "instruction" in cfg.model_fields_set:
            raise ValueError(
                f"{cls.namespace} does not accept top-level instruction"
            )
        task_params = {} if cfg.task is None else dict(cfg.task.params)
        instruction = task_params.pop("instruction", None)
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(
                "task.params.instruction must be a non-empty string"
            )

        from robo_orchard_sim.orchard_env.orchard_env import OrchardEnv
        from robo_orchard_sim.task_components.instructions.base import (
            LiteralInstruction,
        )

        registry = resolver.registry
        scene = cls._build_generated_usd_scene(
            cfg.scene, registry=registry, config_path=config_path
        )

        return OrchardEnv(
            scene=scene,
            embodiment=build_embodiment(cfg.embodiment),
            task=cls._build_bound_task(
                scene, registry, task_params, LiteralInstruction(instruction)
            ),
        )

    @classmethod
    def _build_bound_task(cls, scene, registry, task_params, instruction):
        from robo_orchard_sim.orchard_env.task_templates.sorting_task import (
            SortingTask,
            SortingTaskParams,
        )

        params = SortingTaskParams.model_validate(task_params)
        assets = bind_placement_assets(
            scene, registry, params.placements, task_name=cls.namespace
        )
        return SortingTask(
            assets=assets, params=params, instruction=instruction
        )
