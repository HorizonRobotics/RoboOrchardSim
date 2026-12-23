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

"""Assemble fixed-source original tasks, without generation-time queries."""

from __future__ import annotations

from robo_orchard_sim.benchmark.base import (
    TaskDefinition,
    build_embodiment,
    build_scene,
)
from robo_orchard_sim.benchmark.composite.config import (
    _resolve_path,
    load_composite_params,
)
from robo_orchard_sim.benchmark.registration import (
    _get_task_definition,
    register_task,
)
from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets
from robo_orchard_sim.orchard_env.orchard_env import OrchardEnv
from robo_orchard_sim.orchard_env.scene.generated_usd_scene import (
    GeneratedUsdScene,
)
from robo_orchard_sim.orchard_env.task_templates.composite_task import (
    CompositeStep,
    CompositeTask,
)
from robo_orchard_sim.task_components.instructions.counterfactual import (
    counterfactual_condition_for_task,
)


@register_task
class CompositeTaskDefinition(TaskDefinition):
    """One source, one robot, and a queue of independently scored leaves."""

    namespace = "composite"

    @classmethod
    def build(cls, resolver=None, config_path=None) -> OrchardEnv:
        """Consume only final bindings; never reselect a scene target."""
        if resolver is None or config_path is None:
            raise ValueError("composite requires resolver and config_path")
        path = _resolve_path(config_path)
        cfg = cls._load_config(config_path=str(path))
        return cls.build_from_config(
            cfg=cfg,
            params=load_composite_params(path),
            registry=resolver.registry,
            config_dir=path.parent,
        )

    @classmethod
    def build_from_config(
        cls, *, cfg, params, registry, config_dir
    ) -> OrchardEnv:
        """Validate compiled configuration before publishing it."""
        if cfg.scene is None or cfg.scene.type != "generated_usd":
            raise ValueError("composite requires a generated_usd scene")
        if cfg.embodiment is None:
            raise ValueError("composite requires an explicit embodiment")
        scene_cfg = cfg.scene.model_copy(deep=True)
        if "usd_path" not in scene_cfg.params:
            raise ValueError("generated_usd scene requires usd_path")
        scene_cfg.params["usd_path"] = str(
            _resolve_path(scene_cfg.params["usd_path"], config_dir)
        )
        scene = build_scene(scene_cfg, registry=registry)
        if not isinstance(scene, GeneratedUsdScene):
            raise TypeError("generated_usd must construct GeneratedUsdScene")
        steps = []
        for node in params.subtask_queue:
            definition = _get_task_definition(node.task_type)
            domains = dict(node.role_candidates or {})
            for role_id, target in node.role_bindings.items():
                domains.setdefault(role_id, [target.scene_name])
                if target.scene_name not in domains[role_id]:
                    raise ValueError(
                        f"{node.id}/{role_id}: binding outside domain"
                    )
            candidates = {}
            for role_id, names in domains.items():
                if not names or len(names) != len(set(names)):
                    raise ValueError(
                        f"{node.id}/{role_id}: invalid candidates"
                    )
                try:
                    candidates[role_id] = [
                        scene.object_specs[name] for name in names
                    ]
                except KeyError as error:
                    raise ValueError(
                        f"{node.id}: unknown source instance {error}"
                    ) from error
            assets = TaskAssets(role_candidates=candidates)
            definition.validate_explicit_assets(
                assets=assets,
                registry=registry,
                role_bindings=node.role_bindings,
                config_path=node.yaml,
            )
            task = definition.build_task_from_assets(
                assets=assets,
                config_path=node.yaml,
                role_bindings=node.role_bindings,
            )
            if counterfactual_condition_for_task(task) is not None:
                raise ValueError(
                    "composite does not support counterfactual tasks"
                )
            steps.append(
                CompositeStep(
                    id=node.id,
                    task_type=node.task_type,
                    instruction=node.instruction,
                    task=task,
                    role_bindings=node.role_bindings,
                )
            )
        return OrchardEnv(
            scene=scene,
            embodiment=build_embodiment(cfg.embodiment),
            task=CompositeTask(params=params, steps=tuple(steps)),
        )
