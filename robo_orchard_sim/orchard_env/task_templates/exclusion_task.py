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

"""Fixed placement and joint goals with explicit exclusions."""

from __future__ import annotations

from pydantic import ConfigDict, Field, FiniteFloat, model_validator
from robo_orchard_core.utils.config import Config

from robo_orchard_sim.orchard_env.task_templates.exclusion_score import (
    ExclusionValidator,
)
from robo_orchard_sim.orchard_env.task_templates.sorting_task import (
    SortingPlacement,
    SortingTask,
    SortingTaskParams,
)
from robo_orchard_sim.task_components.validators.physical_entity import (
    SceneJointKey,
)


class JointPositionGoal(Config):
    """One physical joint and its acceptable range in runtime units."""

    model_config = ConfigDict(extra="forbid")

    scene_name: str = Field(min_length=1)
    joint: str = Field(min_length=1)
    position_range: tuple[FiniteFloat, FiniteFloat]

    @property
    def key(self) -> SceneJointKey:
        """Return the concrete joint identity used by observation."""
        return SceneJointKey(self.scene_name, self.joint)

    @model_validator(mode="after")
    def validate_range(self) -> JointPositionGoal:
        if not self.scene_name.strip() or not self.joint.strip():
            raise ValueError("Joint goals require non-empty names.")
        lower, upper = self.position_range
        if lower > upper:
            raise ValueError(
                "Joint position_range must be ordered [min, max]."
            )
        return self


class Exclusions(Config):
    """Forbidden rigid lifts and required terminal joint states."""

    model_config = ConfigDict(extra="forbid")

    objects: tuple[str, ...] = ()
    joints: tuple[JointPositionGoal, ...] = ()


class ExclusionTaskParams(SortingTaskParams):
    """Share placement validation and add explicit joint state goals."""

    placements: tuple[SortingPlacement, ...] = ()
    joint_goals: tuple[JointPositionGoal, ...] = ()
    exclude: Exclusions = Field(default_factory=Exclusions)

    @model_validator(mode="after")
    def validate_exclusion(self) -> ExclusionTaskParams:
        if not self.placements and not self.joint_goals:
            raise ValueError("Exclusion requires at least one positive goal.")
        objects = self.exclude.objects
        if any(not name.strip() for name in objects):
            raise ValueError("exclude.objects must contain non-empty names.")
        if len(set(objects)) != len(objects):
            raise ValueError("exclude.objects must not contain duplicates.")
        overlap = set(objects).intersection(
            placement.item for placement in self.placements
        )
        if overlap:
            raise ValueError(
                f"exclude.objects overlaps with placement items: "
                f"{sorted(overlap)}."
            )
        goal_joints = {goal.key for goal in self.joint_goals}
        excluded_joints = {goal.key for goal in self.exclude.joints}
        if len(goal_joints) != len(self.joint_goals) or len(
            excluded_joints
        ) != len(self.exclude.joints):
            raise ValueError("Joint goal lists must not contain duplicates.")
        if goal_joints & excluded_joints:
            raise ValueError("joint_goals overlaps with exclude.joints.")
        return self


class ExclusionTask(SortingTask):
    """Reuse fixed placement roles without binding exclusions to them."""

    def __init__(self, *, assets, params: ExclusionTaskParams, instruction):
        super().__init__(assets=assets, params=params, instruction=instruction)
        self.params: ExclusionTaskParams = params

    def build_validator(self, context=None) -> ExclusionValidator:
        if context is None:
            raise ValueError("exclusion requires a validator context")
        if context.robot is None and (
            self.params.placements or self.params.exclude.objects
        ):
            raise ValueError("exclusion rigid checks require robot data")
        return ExclusionValidator(
            self.placement_goals(),
            self.params.exclude.objects,
            context=context,
            joint_goals={
                goal.key: goal.position_range
                for goal in self.params.joint_goals
            },
            excluded_joints={
                goal.key: goal.position_range
                for goal in self.params.exclude.joints
            },
        )


class JointOnlyExclusionTask(ExclusionTask):
    """An Exclusion task with no placement roles to bind."""

    roles = {}
