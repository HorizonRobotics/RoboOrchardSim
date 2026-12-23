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

"""Attach registry-backed task views to an existing generated USD scene."""

from __future__ import annotations
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from robo_orchard_core.envs.managers.events import EventManagerCfg

from robo_orchard_sim.asset_manager.registry import AssetRegistry
from robo_orchard_sim.ext.cfg_wrappers.managers.scene_entity_cfg import (
    SceneEntityCfg,
)
from robo_orchard_sim.ext.envs.managers.events.default_reset import (
    DefaultResetTermCfg,
)
from robo_orchard_sim.ext.models.assets.articulation import ArticulationCfg
from robo_orchard_sim.ext.models.assets.asset_cfg import GroupAssetCfg
from robo_orchard_sim.ext.models.scenes.asset_scene import UsdSceneSource
from robo_orchard_sim.orchard_env.assets import ObjectSpec
from robo_orchard_sim.orchard_env.scene.scene_base import SceneBase
from robo_orchard_sim.utils.generated_usd import read_generated_usd


class GeneratedUsdScene(SceneBase):
    """One source owns its background and all existing physical instances."""

    def __init__(
        self,
        usd_path: str,
        registry: AssetRegistry | None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if self.num_envs != 1:
            raise ValueError("Generated USD scenes require num_envs=1")
        if registry is None:
            raise ValueError("Generated USD scenes require an asset registry")
        self.source = read_generated_usd(usd_path)
        specs = {}
        for instance in self.source.instances:
            meta = registry.get_meta(instance.uuid)
            if (
                meta.spec_type != instance.spec_type
                or Path(meta.usd_path).resolve() != instance.usd_path
            ):
                raise ValueError(
                    f"Source/registry identity mismatch: {instance.scene_name}"
                )
            namespace, name = instance.scene_name.split("/", 1)
            specs[instance.scene_name] = registry.build_spec(
                meta,
                name=name,
                role="object",
            ).with_default_namespace(namespace)
        self._object_specs = specs

    @property
    def object_specs(self) -> Mapping[str, ObjectSpec]:
        """Expose per-instance specs without sampling or UUID deduplication."""
        return MappingProxyType(self._object_specs)

    def get_usd_source(self) -> UsdSceneSource:
        """Return the layer composed before typed assets are constructed."""
        return UsdSceneSource(
            usd_path=str(self.source.usd_path),
            scaled_receivers={
                instance.prim_path: instance.scaled_receiver
                for instance in self.source.instances
                if instance.scaled_receiver is not None
            },
        )

    def get_assets_cfg(self) -> dict[str, GroupAssetCfg]:
        """Retain original typed metadata, attached to real physical prims."""
        objects = {}
        for instance in self.source.instances:
            cfg = self._object_specs[instance.scene_name].to_isaac_cfg()
            cfg.prim_path = instance.prim_path
            cfg.spawn = None
            cfg.init_state.pos = instance.root_state.pose_world[:3]
            cfg.init_state.rot = instance.root_state.pose_world[3:]
            cfg.init_state.lin_vel = instance.root_state.linear_velocity
            cfg.init_state.ang_vel = instance.root_state.angular_velocity
            if isinstance(cfg, ArticulationCfg):
                cfg.init_state.joint_pos = {
                    joint.name: joint.position
                    for joint in instance.joint_states
                }
                cfg.init_state.joint_vel = {
                    joint.name: joint.velocity
                    for joint in instance.joint_states
                }
            objects[instance.scene_name.split("/", 1)[1]] = cfg
        return {"objects": GroupAssetCfg(**objects)}

    def get_event_cfg(self) -> EventManagerCfg:
        """Restore source defaults and targets only at episode reset."""
        return EventManagerCfg(
            terms={
                "reset_generated_objects": DefaultResetTermCfg(
                    trigger_topic="reset",
                    reset_joint_targets=True,
                    asset_cfgs=[
                        SceneEntityCfg(name=instance.scene_name)
                        for instance in self.source.instances
                    ],
                ),
            }
        )
