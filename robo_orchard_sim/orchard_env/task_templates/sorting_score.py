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

"""Task validator for unordered Sorting goals."""

from __future__ import annotations
from collections.abc import Sequence

from robo_orchard_sim.task_components.validators.base import (
    Validator,
    ValidatorOutput,
)
from robo_orchard_sim.task_components.validators.checkers import (
    SceneCheckerSuite,
)
from robo_orchard_sim.task_components.validators.context import (
    ValidatorContext,
)
from robo_orchard_sim.task_components.validators.pnp_rubric import (
    PnPMeasurements,
)
from robo_orchard_sim.task_components.validators.unordered_placement import (
    ITEM_ROLE as ITEM_ROLE,
    RECEIVER_ROLE as RECEIVER_ROLE,
    UnorderedPlacementScore,
)


class SortingValidator(Validator):
    """Score all specified placements together on the current frame."""

    def __init__(
        self,
        goals: Sequence[tuple[str, str]],
        *,
        context: ValidatorContext,
    ) -> None:
        self._placement = UnorderedPlacementScore(goals)
        super().__init__(
            criteria=[],
            criteria_name=[],
            context=context,
            checker_suite=SceneCheckerSuite(
                (
                    self._placement.geometry_checker(),
                    PnPMeasurements().contact_checker(),
                )
            ),
            metric_store=self._placement.store,
        )

    def score(self, env, env_idx: int = 0) -> ValidatorOutput:
        """Use only the current frame for both completion and progress."""
        return self._placement.score(env, env_idx)

    def check_success(self) -> bool:
        """Check the observed frame, not the base validator history."""
        return self.score(None).success
