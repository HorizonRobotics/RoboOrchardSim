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

from pydantic import ConfigDict, Field, field_validator
from robo_orchard_core.envs.managers.events import EventManagerCfg
from robo_orchard_core.utils.config import Config

from robo_orchard_sim.orchard_env.task_spec import RoleSpec
from robo_orchard_sim.orchard_env.task_templates.sorting_score import (
    ITEM_ROLE,
    RECEIVER_ROLE,
    SortingValidator,
)
from robo_orchard_sim.orchard_env.task_templates.task_base import TaskBase
from robo_orchard_sim.task_components.role_registry import TargetRef

if TYPE_CHECKING:
    from robo_orchard_sim.ext.models.assets.asset_cfg import GroupAssetCfg
    from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets
    from robo_orchard_sim.task_components.instructions.base import (
        InstructionWrapper,
    )
    from robo_orchard_sim.task_components.validators.base import Validator
    from robo_orchard_sim.task_components.validators.context import (
        ValidatorContext,
    )


class SortingPlacement(Config):
    """One fixed pair of scene instance names."""

    model_config = ConfigDict(extra="forbid")

    item: str = Field(min_length=1)
    receiver: str = Field(min_length=1)


class SortingTaskParams(Config):
    """Nonempty, unordered placements with one goal per item."""

    model_config = ConfigDict(extra="forbid")

    placements: tuple[SortingPlacement, ...] = Field(min_length=1)

    @field_validator("placements")
    @classmethod
    def validate_placements(
        cls, placements: tuple[SortingPlacement, ...]
    ) -> tuple[SortingPlacement, ...]:
        """Reject self-placement and conflicting goals for the same item."""
        items = set()
        for placement in placements:
            if placement.item == placement.receiver:
                raise ValueError(f"Cannot place {placement.item!r} on itself.")
            if placement.item in items:
                raise ValueError(
                    f"Sorting has duplicate item {placement.item!r}."
                )
            items.add(placement.item)
        return placements


class SortingTask(TaskBase):
    """One episode with an unordered set of fixed rigid placement goals."""

    roles = {
        ITEM_ROLE: RoleSpec("Objects to sort", cardinality="many"),
        RECEIVER_ROLE: RoleSpec("Destination containers", cardinality="many"),
    }

    def __init__(
        self,
        *,
        assets: TaskAssets,
        params: SortingTaskParams,
        instruction: InstructionWrapper,
    ) -> None:
        super().__init__(assets=assets, instruction=instruction)
        self.params = params

    def get_assets_cfg(self) -> dict[str, GroupAssetCfg]:
        """Leave asset registration to the generated scene."""
        return {}

    def get_event_cfg(self) -> EventManagerCfg:
        """Leave source pose restoration to the generated scene."""
        return EventManagerCfg()

    def get_role_candidates(
        self, role_id: str, *, swap: bool = False
    ) -> list[TargetRef]:
        """Return the same explicitly bound targets for every episode."""
        return [
            TargetRef(spec.scene_name) for spec in self.assets.by_role(role_id)
        ]

    def build_validator(
        self, context: ValidatorContext | None = None
    ) -> Validator:
        """Construct the scoring rubric with the embodiment contact context."""
        if context is None or context.robot is None:
            raise ValueError(
                "sorting requires a validator context with robot data"
            )
        return SortingValidator(self.placement_goals(), context=context)

    def placement_goals(self) -> tuple[tuple[str, str], ...]:
        """Return the configured pairs of physical scene instances."""
        return tuple(
            (placement.item, placement.receiver)
            for placement in self.params.placements
        )
