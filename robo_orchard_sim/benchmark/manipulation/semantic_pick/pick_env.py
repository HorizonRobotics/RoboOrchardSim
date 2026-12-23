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

"""Shared env/task definitions for pick task variants."""

from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from robo_orchard_sim.benchmark.base import TaskDefinition
from robo_orchard_sim.benchmark.manipulation.semantic_pick import (
    action_plan,
)
from robo_orchard_sim.benchmark.registration import register_task

if TYPE_CHECKING:
    from robo_orchard_sim.asset_manager.resolver.asset_resolver import (
        AssetResolver,
    )
    from robo_orchard_sim.benchmark.base import TaskDefinitionConfig
    from robo_orchard_sim.orchard_env.orchard_env import OrchardEnv
    from robo_orchard_sim.task_components.role_registry import RoleRegistry
    from robo_orchard_sim.task_components.trajs_gen.base_executor import (
        BaseExecutorCfg,
    )

_DIR = Path(__file__).resolve().parent
_CONFIG_DIR = _DIR / "configs"


class PickTaskDefinitionBase(TaskDefinition):
    """Shared definition logic for sampled and fixed-scene pick tasks."""

    @staticmethod
    def _apply_light_reset_scene_overrides(
        scene,
        task_params,
    ) -> None:
        """Inject scene light overrides required by light randomization."""
        light_reset = getattr(task_params, "light_reset", None)
        if light_reset is None or not light_reset.enabled:
            return
        if not hasattr(scene, "assets"):
            return

        distant_light = light_reset.distant_light
        if distant_light is None:
            return

        from robo_orchard_sim.ext.cfg_wrappers.assets_cfg import AssetBaseCfg
        from robo_orchard_sim.ext.cfg_wrappers.sim.spawners.lights_cfg import (
            DistantLightCfg,
            DomeLightCfg,
        )
        from robo_orchard_sim.ext.models.assets.xform_asset import (
            XFormPrimAsset,
        )
        from robo_orchard_sim.orchard_env.assets import CustomAssetSpec

        scene.assets.append(
            CustomAssetSpec(
                name="light",
                namespace="background",
                cfg=AssetBaseCfg(
                    class_type=XFormPrimAsset,
                    prim_path="/World/light",
                    spawn=DomeLightCfg(
                        color=(0.75, 0.75, 0.75),
                        intensity=3000.0,
                        visible=False,
                    ),
                ),
            )
        )
        scene.assets.append(
            CustomAssetSpec(
                name=distant_light.asset_name,
                namespace="background",
                cfg=AssetBaseCfg(
                    class_type=XFormPrimAsset,
                    prim_path=distant_light.prim_path,
                    init_state=AssetBaseCfg.InitialStateCfg(
                        pos=distant_light.init_pos,
                        rot=distant_light.init_rot,
                    ),
                    spawn=DistantLightCfg(
                        color=distant_light.color,
                        intensity=distant_light.intensity,
                    ),
                ),
            )
        )

    @classmethod
    def _build_fixed_scene_task(
        cls,
        *,
        cfg: TaskDefinitionConfig,
        task_params: dict[str, Any],
        resolver: AssetResolver,
        config_path: str | None,
    ) -> OrchardEnv:
        from robo_orchard_sim.orchard_env.orchard_env import OrchardEnv
        from robo_orchard_sim.orchard_env.task_templates.pick_task import (
            PickTask,
            PickTaskParams,
        )
        from robo_orchard_sim.task_components.instructions.base import (
            LiteralInstruction,
        )

        if cfg.scene is None or cfg.scene.type != "generated_usd":
            raise ValueError(
                "role_bindings requires scene.type: generated_usd"
            )
        if "instruction" in cfg.model_fields_set:
            raise ValueError(
                "role_bindings does not accept top-level instruction"
            )
        instruction = task_params.pop("instruction", None)
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(
                "task.params.instruction must be a non-empty string"
            )
        bindings = cls._parse_fixed_scene_bindings(
            task_params.pop("role_bindings"), ("pick",)
        )
        if unsupported := task_params.keys() - {
            "camera_reset",
            "reach_dwell_steps",
        }:
            raise ValueError(
                f"Unsupported fixed-scene task.params: {sorted(unsupported)}"
            )
        params = PickTaskParams(**task_params)
        scene = cls._build_generated_usd_scene(
            cfg.scene, registry=resolver.registry, config_path=config_path
        )
        assets = cls._fixed_rigid_role_assets(scene, bindings)
        return OrchardEnv(
            scene=scene,
            embodiment=cls.resolve_embodiment(config_path=config_path),
            task=PickTask(
                assets=assets,
                params=params,
                instruction=LiteralInstruction(instruction),
                scene_owned_assets=True,
            ),
        )

    @classmethod
    def build(
        cls,
        resolver: "AssetResolver | None" = None,
        config_path: str | None = None,
    ) -> "OrchardEnv":
        from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets
        from robo_orchard_sim.orchard_env.orchard_env import OrchardEnv
        from robo_orchard_sim.orchard_env.task_templates.pick_task import (
            PickTask,
            PickTaskParams,
        )

        if resolver is None:
            raise ValueError(
                f"{cls.__name__}.build() requires an AssetResolver. "
                "Construct one from an AssetRegistry and pass it as "
                "resolver=..."
            )

        cfg = cls._load_config(config_path=config_path)
        task_params = {} if cfg.task is None else dict(cfg.task.params)
        if "role_bindings" in task_params:
            if "asset_configs" in cfg.model_fields_set:
                raise ValueError(
                    "Declare exactly one of task.params.role_bindings "
                    "or asset_configs"
                )
            return cls._build_fixed_scene_task(
                cfg=cfg,
                task_params=task_params,
                resolver=resolver,
                config_path=config_path,
            )
        if cfg.scene is not None and cfg.scene.type == "generated_usd":
            raise ValueError(
                "generated_usd requires role_bindings, not asset_configs"
            )
        if "instruction" in task_params:
            raise ValueError("task.params.instruction requires role_bindings")

        asset_configs = cls.resolve_asset_configs(config_path=config_path)
        if not asset_configs:
            raise ValueError(
                f"{cls.__name__} needs asset_configs in the task YAML "
                f"at {config_path or cls.config_path}."
            )

        params = PickTaskParams(
            **cls.resolve_task_params(config_path=config_path)
        )
        instruction = cls.resolve_instruction(config_path=config_path)
        attr_name = None if instruction is None else instruction.attribute_name
        if attr_name == "color":
            # Apply before NOT splits so every sampled role inherits the
            # restriction. Clones inherit their source asset's color.
            asset_configs = deepcopy(asset_configs)
            for entry in asset_configs.values():
                if "same_as" not in entry and "usd_path" not in entry:
                    entry["filter"] = {
                        **(entry.get("filter") or {}),
                        "single_color": True,
                    }
        logic_mode = getattr(params, "logic_mode", None)
        if logic_mode is not None:
            from robo_orchard_sim.task_components.logic_mode import (
                rewrite_asset_configs_for_logic_mode,
            )

            asset_configs = rewrite_asset_configs_for_logic_mode(
                asset_configs,
                logic_mode=logic_mode,
                scope_type="color" if attr_name == "color" else "category",
                distractor_key="distractors",
                anchor_role="pick",
            )
        resolved = resolver.resolve(asset_configs)
        task_assets = TaskAssets.from_resolved(resolved)
        scene = cls.resolve_scene(config_path=config_path)
        cls._apply_light_reset_scene_overrides(scene, params)

        return OrchardEnv(
            scene=scene,
            embodiment=cls.resolve_embodiment(config_path=config_path),
            task=PickTask(
                assets=task_assets,
                params=params,
                instruction=instruction,
            ),
        )

    @classmethod
    def build_atomic_action_plan(
        cls,
        orchard_env: "OrchardEnv",
        *,
        role_registry: RoleRegistry | None = None,
    ) -> list["BaseExecutorCfg"]:
        """Build the default atomic action plan for semantic pick."""
        del cls
        return action_plan.build_task_atomic_action_plan(
            orchard_env, role_registry=role_registry
        )


def _make_pick_task_definition_class(
    *,
    class_name: str,
    namespace: str,
    yaml_name: str,
) -> type[PickTaskDefinitionBase]:
    task_cls = type(
        class_name,
        (PickTaskDefinitionBase,),
        {
            "__doc__": f"Task definition for the '{namespace}' pick variant.",
            "__module__": __name__,
            "namespace": namespace,
            "config_path": str(_CONFIG_DIR / yaml_name),
        },
    )
    return cast(type[PickTaskDefinitionBase], register_task(task_cls))


PickCategoryTaskDefinition = _make_pick_task_definition_class(
    class_name="PickCategoryTaskDefinition",
    namespace="pick_category",
    yaml_name="pick_category.yaml",
)
PickAttributeTaskDefinition = _make_pick_task_definition_class(
    class_name="PickAttributeTaskDefinition",
    namespace="pick_attribute",
    yaml_name="pick_attribute.yaml",
)

__all__ = [
    "PickTaskDefinitionBase",
    "PickCategoryTaskDefinition",
    "PickAttributeTaskDefinition",
]
