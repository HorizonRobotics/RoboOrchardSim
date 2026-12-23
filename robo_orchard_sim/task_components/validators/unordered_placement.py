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

"""Current-frame scoring for a fixed set of placement pairs."""

from __future__ import annotations
from collections.abc import Sequence
from functools import partial

from robo_orchard_sim.task_components.validators.base import (
    ValidatorOutput,
)
from robo_orchard_sim.task_components.validators.checkers import (
    WithinXYChecker,
)
from robo_orchard_sim.task_components.validators.metrics import (
    EntityMetricSelector,
    EntityPairMetricSelector,
    MetricStore,
)
from robo_orchard_sim.task_components.validators.pnp_rubric import (
    rigid_release_selector,
)
from robo_orchard_sim.task_components.validators.role_scope import RoleScope

ITEM_ROLE = "item"
RECEIVER_ROLE = "receiver"


class UnorderedPlacementScore:
    """Score all specified placements together on the current frame."""

    def __init__(
        self,
        goals: Sequence[tuple[str, str]],
    ) -> None:
        if not goals:
            raise ValueError("Sorting requires at least one goal.")
        scope = RoleScope.from_role_members(
            {
                ITEM_ROLE: (item for item, _ in goals),
                RECEIVER_ROLE: (receiver for _, receiver in goals),
            }
        )
        self.store = MetricStore(scope)
        contacted = partial(
            EntityMetricSelector, metric_store=self.store, metric="contacted"
        )
        self._placements = {
            item: rigid_release_selector(
                EntityPairMetricSelector(
                    metric_store=self.store,
                    subject_id=item,
                    object_id=receiver,
                    metric="within_xy",
                ),
                contacted(entity_id=item),
            )
            for item, receiver in goals
        }
        if len(self._placements) != len(goals):
            raise ValueError("Sorting goals must have distinct items.")

    @staticmethod
    def geometry_checker() -> WithinXYChecker:
        """Create the XY containment checker for these roles."""
        return WithinXYChecker(ITEM_ROLE, RECEIVER_ROLE)

    def score(self, env, env_idx: int = 0) -> ValidatorOutput:
        """Use only the current frame for both completion and progress."""
        reached = {
            item: placement(env, env_idx)
            for item, placement in self._placements.items()
        }
        return ValidatorOutput(
            success=all(reached.values()),
            progress=sum(reached.values()) / len(reached),
            metrics={"criteria_reached": reached},
        )
