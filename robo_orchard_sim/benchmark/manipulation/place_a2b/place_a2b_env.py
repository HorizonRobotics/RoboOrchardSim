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

"""Shared env/task definitions for place-a2b task variants."""

from __future__ import annotations
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robo_orchard_sim.benchmark.base import TaskDefinition
from robo_orchard_sim.benchmark.manipulation.place_a2b.action_plan import (
    build_task_atomic_action_plan,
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


class PlaceA2BTaskDefinitionBase(TaskDefinition):
    """Shared definition logic for resolver-backed place-a2b tasks."""

    @classmethod
    def validate_explicit_assets(
        cls, *, assets, registry, role_bindings, config_path=None
    ) -> None:
        """Keep base role qualifications when a leaf overrides parameters."""
        super().validate_explicit_assets(
            assets=assets,
            registry=registry,
            role_bindings=role_bindings,
        )
        if config_path is not None:
            super().validate_explicit_assets(
                assets=assets,
                registry=registry,
                role_bindings=role_bindings,
                config_path=config_path,
            )

    @classmethod
    def explicit_asset_constraints(cls, *, config_path, role_bindings):
        """A semantic receiver body need not classify its parent as a bowl."""
        configs = super().explicit_asset_constraints(
            config_path=config_path, role_bindings=role_bindings
        )
        target = role_bindings.get("place")
        if (
            config_path is None
            and target is not None
            and target.semantic_name is not None
        ):
            configs.pop("place", None)
        return configs

    @classmethod
    def build_task_from_assets(
        cls, *, assets, config_path=None, role_bindings=None
    ):
        """Reuse this recipe with scene-owned, already resolved objects."""
        from robo_orchard_sim.orchard_env.task_templates import place_a2b_task

        return place_a2b_task.PlaceA2BTask(
            assets=assets,
            params=place_a2b_task.PlaceA2BTaskParams(
                **cls.resolve_task_params(config_path=config_path)
            ),
            instruction=cls.resolve_instruction(config_path=config_path),
            role_bindings=role_bindings,
        )

    @staticmethod
    def _apply_light_reset_scene_overrides(scene, task_params) -> None:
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
        from robo_orchard_sim.orchard_env.task_templates import (
            place_a2b_task,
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
            task_params.pop("role_bindings"), ("pick", "place")
        )
        if bindings["pick"] == bindings["place"]:
            raise ValueError(
                "pick and place must bind different scene instances"
            )

        allowed_params = (
            place_a2b_task.PlaceA2BTaskParams.model_fields.keys()
            - {"pose_reset", "light_reset", "texture_reset"}
        )
        if unsupported := task_params.keys() - allowed_params:
            raise ValueError(
                f"Unsupported fixed-scene task.params: {sorted(unsupported)}"
            )
        params = place_a2b_task.PlaceA2BTaskParams(**task_params)
        scene = cls._build_generated_usd_scene(
            cfg.scene, registry=resolver.registry, config_path=config_path
        )
        assets = cls._fixed_rigid_role_assets(scene, bindings)
        cls.validate_explicit_assets(
            assets=assets, registry=resolver.registry, role_bindings=bindings
        )
        return OrchardEnv(
            scene=scene,
            embodiment=cls.resolve_embodiment(config_path=config_path),
            task=place_a2b_task.PlaceA2BTask(
                assets=assets,
                params=params,
                instruction=LiteralInstruction(instruction),
                role_bindings=bindings,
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

        if resolver is None:
            raise ValueError(
                f"{cls.__name__}.build() requires an AssetResolver. "
                "Construct one from an AssetRegistry and pass it as "
                "resolver=..."
            )
        cfg = cls._load_config(config_path=config_path)
        task_params = {} if cfg.task is None else dict(cfg.task.params)
        has_bindings = "role_bindings" in task_params
        has_asset_configs = "asset_configs" in cfg.model_fields_set
        if has_bindings == has_asset_configs:
            raise ValueError(
                "Declare exactly one of task.params.role_bindings "
                "or asset_configs"
            )
        if has_bindings:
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
                f"{cls.__name__} needs non-empty asset_configs in task YAML "
                f"at {config_path or cls.config_path}."
            )

        logic_mode = task_params.get("logic_mode")
        if logic_mode is not None:
            from robo_orchard_sim.task_components.logic_mode import (
                rewrite_asset_configs_for_logic_mode,
            )

            logic_role = task_params.get("logic_role", "pick")
            if logic_role == "pick":
                asset_configs = rewrite_asset_configs_for_logic_mode(
                    asset_configs,
                    logic_mode=logic_mode,
                    scope_type="category",
                    distractor_key="distractors_pick",
                    anchor_role="pick",
                )
            elif logic_role == "place":
                asset_configs = rewrite_asset_configs_for_logic_mode(
                    asset_configs,
                    logic_mode=logic_mode,
                    scope_type="place",
                    distractor_key="distractors_place",
                    anchor_role="place",
                )
        resolved = resolver.resolve(asset_configs)
        task_assets = TaskAssets.from_resolved(resolved)
        task = cls.build_task_from_assets(
            assets=task_assets, config_path=config_path
        )
        scene = cls.resolve_scene(config_path=config_path)
        cls._apply_light_reset_scene_overrides(scene, task.params)

        return OrchardEnv(
            scene=scene,
            embodiment=cls.resolve_embodiment(config_path=config_path),
            task=task,
        )

    @classmethod
    def build_atomic_action_plan(
        cls,
        orchard_env: "OrchardEnv",
        *,
        role_registry: RoleRegistry | None = None,
    ) -> list[BaseExecutorCfg]:
        """Build the default atomic action plan for place-a2b."""
        del cls
        return build_task_atomic_action_plan(
            orchard_env, role_registry=role_registry
        )


def _make_place_a2b_task_definition_class(
    *,
    class_name: str,
    namespace: str,
    yaml_name: str,
) -> type[PlaceA2BTaskDefinitionBase]:
    task_cls = type(
        class_name,
        (PlaceA2BTaskDefinitionBase,),
        {
            "__doc__": (
                f"Task definition for the '{namespace}' place-a2b variant."
            ),
            "__module__": __name__,
            "namespace": namespace,
            "config_path": str(_CONFIG_DIR / yaml_name),
        },
    )
    return register_task(task_cls)


PlaceA2BTaskDefinition = _make_place_a2b_task_definition_class(
    class_name="PlaceA2BTaskDefinition",
    namespace="place_a2b",
    yaml_name="place_a2b.yaml",
)

__all__ = [
    "PlaceA2BTaskDefinitionBase",
    "PlaceA2BTaskDefinition",
]
