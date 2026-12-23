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

"""Ordered original leaves and conflict-checked shared configuration."""

from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel
from robo_orchard_core.envs.managers.actions.action_manager import (
    ActionManagerCfg,
)
from robo_orchard_core.envs.managers.events import EventManagerCfg
from robo_orchard_core.envs.managers.observations.observation_manager import (
    ObservationManagerCfg,
)

from robo_orchard_sim.orchard_env.task_templates.composite_params import (
    CompositeTaskParams,
)
from robo_orchard_sim.task_components.role_registry import TargetRef

if TYPE_CHECKING:
    from robo_orchard_sim.ext.envs.managers.record import RecordTermBaseCfg
    from robo_orchard_sim.ext.models.assets.asset_cfg import GroupAssetCfg
    from robo_orchard_sim.orchard_env.task_templates.task_base import TaskBase


@dataclass(frozen=True)
class CompositeStep:
    """One separately constructed original task and its fixed bindings."""

    id: str
    task_type: str
    instruction: str
    task: TaskBase
    role_bindings: Mapping[str, TargetRef]


def _signature(value: Any) -> Any:
    if isinstance(value, slice):
        return ("slice", value.start, value.stop, value.step)
    if isinstance(value, partial):
        return (
            "partial",
            _signature(value.func),
            _signature(value.args),
            _signature(value.keywords),
        )
    if isinstance(value, BaseModel):
        return (type(value), _signature(dict(value)))
    if isinstance(value, Mapping):
        return tuple(
            sorted((key, _signature(item)) for key, item in value.items())
        )
    if isinstance(value, (tuple, list)):
        return tuple(_signature(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_signature(item) for item in value)
    if (
        isinstance(value, (str, bytes, int, float, bool, Enum, Path))
        or value is None
    ):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value),
            tuple(
                (item.name, _signature(value.__dict__[item.name]))
                for item in fields(value)
            ),
        )
    if callable(value):
        return (value.__module__, value.__qualname__)
    raise TypeError(f"Unsupported composite config value: {type(value)}")


def _add_unique(destination: dict, name: str, cfg: Any) -> None:
    if name in destination:
        if _signature(destination[name]) != _signature(cfg):
            raise ValueError(f"Conflicting composite term: {name}")
    else:
        destination[name] = cfg


class CompositeTask:
    """A config provider and queue, not a second task or scoring system."""

    def __init__(
        self, *, params: CompositeTaskParams, steps: tuple[CompositeStep, ...]
    ):
        if len(steps) != len(params.subtask_queue) or any(
            (step.id, step.task_type, step.instruction)
            != (node.id, node.task_type, node.instruction)
            for step, node in zip(steps, params.subtask_queue, strict=True)
        ):
            raise ValueError("Composite steps do not match subtask_queue")
        self.params = params
        self.steps = tuple(steps)

    def get_assets_cfg(self) -> dict[str, GroupAssetCfg]:
        """Only aggregate extras; the source scene owns all object specs."""
        from robo_orchard_sim.ext.models.assets.asset_cfg import GroupAssetCfg

        groups: dict[str, GroupAssetCfg] = {}
        for step in self.steps:
            owned = step.task.assets.flatten()
            for namespace, group in step.task.get_assets_cfg().items():
                for name, cfg in group.items():
                    if f"{namespace}/{name}" not in owned:
                        _add_unique(
                            groups.setdefault(namespace, GroupAssetCfg()),
                            name,
                            cfg,
                        )
        return groups

    def get_observation_cfg(self) -> ObservationManagerCfg:
        """Merge compatible groups and terms, retaining all group options."""
        groups: dict = {}
        for step in self.steps:
            for name, group in step.task.get_observation_cfg().groups.items():
                if name not in groups:
                    groups[name] = group.model_copy(deep=True)
                    continue
                existing_options = dict(groups[name])
                incoming_options = dict(group)
                existing_options.pop("terms")
                incoming_options.pop("terms")
                if _signature(existing_options) != _signature(
                    incoming_options
                ):
                    raise ValueError(f"Conflicting observation group: {name}")
                for term_name, cfg in group.terms.items():
                    _add_unique(groups[name].terms, term_name, cfg)
        return ObservationManagerCfg(groups=groups)

    def get_action_cfg(self) -> ActionManagerCfg:
        """Collect actions without relaxing global duplicate checks."""
        terms: dict = {}
        for step in self.steps:
            for name, cfg in step.task.get_action_cfg().terms.items():
                _add_unique(terms, name, cfg)
        return ActionManagerCfg(terms=terms)

    def get_event_cfg(self) -> EventManagerCfg:
        """Source restore replaces leaf randomization, not unrelated events."""
        from robo_orchard_sim.ext.envs.managers.events import joint_state_reset
        from robo_orchard_sim.ext.envs.managers.events.light_reset import (
            LightResetTermCfg,
        )
        from robo_orchard_sim.ext.envs.managers.events.pose_reset import (
            PoseResetTermCfg,
        )
        from robo_orchard_sim.ext.envs.managers.events.texture_reset import (
            TextureResetTermCfg,
        )

        replaced = (
            PoseResetTermCfg,
            joint_state_reset.JointStateResetTermCfg,
            LightResetTermCfg,
            TextureResetTermCfg,
        )
        terms: dict = {}
        for step in self.steps:
            for name, cfg in step.task.get_event_cfg().terms.items():
                if not isinstance(cfg, replaced):
                    _add_unique(terms, name, cfg)
        return EventManagerCfg(terms=terms)

    def get_record_terms(self) -> dict[str, RecordTermBaseCfg]:
        """Keep the original metadata, instruction and TF contracts once."""
        terms: dict[str, RecordTermBaseCfg] = {}
        for step in self.steps:
            for name, cfg in step.task.get_record_terms().items():
                _add_unique(terms, name, cfg)
        return terms
