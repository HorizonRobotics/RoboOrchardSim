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

"""Configuration-only interface shared by leaves and task containers."""

from __future__ import annotations
from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from robo_orchard_core.envs.managers.actions.action_manager import (
        ActionManagerCfg,
    )
    from robo_orchard_core.envs.managers.events import EventManagerCfg
    from robo_orchard_core.envs.managers.observations import (
        observation_manager,
    )

    from robo_orchard_sim.ext.envs.managers.record import RecordTermBaseCfg
    from robo_orchard_sim.ext.models.assets.asset_cfg import GroupAssetCfg


class TaskConfigProvider(Protocol):
    """Supply environment fragments without pretending to be a scored leaf."""

    def get_assets_cfg(self) -> dict[str, GroupAssetCfg]: ...

    def get_observation_cfg(
        self,
    ) -> observation_manager.ObservationManagerCfg: ...

    def get_action_cfg(self) -> ActionManagerCfg: ...

    def get_event_cfg(self) -> EventManagerCfg: ...

    def get_record_terms(self) -> Mapping[str, RecordTermBaseCfg]: ...
