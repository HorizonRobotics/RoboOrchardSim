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

"""Score current-frame goals and explicit Exclusion constraints."""

from __future__ import annotations
import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from robo_orchard_sim.task_components.validators.base import (
    Validator,
    ValidatorOutput,
)
from robo_orchard_sim.task_components.validators.checkers import (
    JointStateChecker,
    SceneCheckerSuite,
)
from robo_orchard_sim.task_components.validators.metrics import MetricStore
from robo_orchard_sim.task_components.validators.observation_frame import (
    ObservationFrame,
)
from robo_orchard_sim.task_components.validators.physical_entity import (
    SceneJointKey,
)
from robo_orchard_sim.task_components.validators.pnp_rubric import (
    DEFAULT_REACH_DWELL_STEPS,
    PICK_ROLE,
    RigidPnPRubric,
)
from robo_orchard_sim.task_components.validators.role_scope import RoleScope
from robo_orchard_sim.task_components.validators.unordered_placement import (
    UnorderedPlacementScore,
)


class ExclusionValidator(Validator):
    """Combine placement, joint state and forbidden lift checks."""

    fixed_horizon = True

    def __init__(
        self,
        goals,
        excluded_objects,
        *,
        context,
        joint_goals: Mapping[SceneJointKey, tuple[float, float]] | None = None,
        excluded_joints: Mapping[SceneJointKey, tuple[float, float]]
        | None = None,
    ):
        self._joint_goals = dict(joint_goals or {})
        self._excluded_joints = dict(excluded_joints or {})
        self._positive_count = len(goals) + len(self._joint_goals)
        if not self._positive_count:
            raise ValueError("Exclusion requires at least one positive goal.")
        joint_ranges = self._joint_goals | self._excluded_joints
        self._joint_checker = JointStateChecker(
            joint_keys=tuple(joint_ranges), position_ranges=joint_ranges
        )
        self._joint_scope = RoleScope.from_entities(joint_ranges)
        self._placement = UnorderedPlacementScore(goals) if goals else None
        placement_store = (
            self._placement.store
            if self._placement is not None
            else MetricStore(RoleScope.from_entities(()))
        )
        self._lift_scope = RoleScope.from_role_members(
            {PICK_ROLE: excluded_objects} if excluded_objects else {}
        )
        self._domain = RoleScope.from_entities(
            (*placement_store.scope.entities, *self._lift_scope.entities)
        )
        self._rubric = RigidPnPRubric(
            reach_dwell_steps=DEFAULT_REACH_DWELL_STEPS
        )
        self._reader = (
            self._rubric.measurements.contact_checker()
            if self._domain.entities
            else None
        )
        self._prepared = False
        self._output = ValidatorOutput(success=False, progress=0.0, metrics={})
        self._lift_store = MetricStore(self._lift_scope)
        self._attempts = {
            root: self._rubric.attempt(self._lift_store, root)
            for root in self._lift_scope.entities
        }
        super().__init__(
            criteria=[],
            criteria_name=[],
            context=context,
            checker_suite=SceneCheckerSuite(
                (self._placement.geometry_checker(),)
                if self._placement is not None
                else ()
            ),
            metric_store=placement_store,
        )

    def prepare(self, env) -> None:
        """Bind all contact filters before collecting action-step evidence."""
        assert self.context is not None
        if self._prepared:
            return
        if self._reader is not None:
            self._reader.prepare(env, self.context, self._domain)
        self._prepared = True

    def _evaluate_rigid(self, env, env_idx):
        if self._reader is None:
            return {}, {}
        assert self.context is not None
        assert self.checker_suite is not None
        assert self.metric_store is not None
        parameters = self._rubric.measurements
        frame = ObservationFrame(
            env,
            env_idx,
            self.context,
            self._domain,
            self._reader,
            parameters,
            (),
        )
        reached = {}
        if self._placement is not None:
            placement_scope = self.metric_store.scope
            placement = self.checker_suite.evaluate(
                env, self.context, placement_scope, env_idx
            )
            contacted = frame.metrics(
                parameters,
                self.context,
                placement_scope,
                (),
                include_placement=False,
            ).unary.get("contacted", {})
            self.metric_store.update(
                replace(placement, unary={"contacted": contacted})
            )
            reached = self._placement.score(env, env_idx).metrics[
                "criteria_reached"
            ]
        if self._attempts:
            self._lift_store.update(
                frame.metrics(
                    parameters,
                    self.context,
                    self._lift_scope,
                    (),
                    include_placement=False,
                )
            )
        violations = {
            root: frame.evidence(root)
            for root, attempt in self._attempts.items()
            if attempt.score(env, env_idx).success
        }
        return reached, violations

    def _evaluate_joints(self, env, env_idx):
        assert self.context is not None
        observed = self._joint_checker.evaluate(
            env, self.context, self._joint_scope, env_idx
        )
        results = []
        for role, goals in (
            ("goal", self._joint_goals),
            ("exclude", self._excluded_joints),
        ):
            for key, position_range in goals.items():
                position = observed.values["joint_position"][key]
                if not math.isfinite(position):
                    raise ValueError(f"Non-finite joint position for {key}.")
                lower, upper = position_range
                results.append(
                    {
                        "role": role,
                        "scene_name": key.scene_name,
                        "joint": key.joint_name,
                        "position": position,
                        "position_range": [lower, upper],
                        "reached": observed.unary["joint_in_range"][key],
                    }
                )
        return results

    def evaluate(self, env, env_idx=0):
        self.prepare(env)
        placements, object_violations = self._evaluate_rigid(env, env_idx)
        joint_results = self._evaluate_joints(env, env_idx)
        joint_violations = [
            result
            for result in joint_results
            if result["role"] == "exclude" and not result["reached"]
        ]
        met_count = sum(placements.values()) + sum(
            result["reached"]
            for result in joint_results
            if result["role"] == "goal"
        )
        metrics: dict[str, Any] = {"criteria_reached": placements}
        if joint_results:
            metrics["joint_states"] = joint_results
        reason = None
        if object_violations or joint_violations:
            reason = (
                "excluded_object_lifted"
                if object_violations
                else "excluded_joint_out_of_range"
            )
            evidence: dict[str, Any] = {"failure_reason": reason}
            if object_violations:
                evidence["objects"] = object_violations
            if joint_violations:
                evidence["joints"] = joint_violations
            metrics["exclusion"] = evidence
        self._output = ValidatorOutput(
            success=reason is None and met_count == self._positive_count,
            progress=0.0 if reason else met_count / self._positive_count,
            metrics=metrics,
            failed=reason is not None,
            failure_reason=reason,
        )
        return self._output

    def finalize(self) -> ValidatorOutput:
        """Use the final action frame without advancing any lift attempts."""
        return self._output

    def score(self, env, env_idx=0):
        """Return the last evaluated frame without advancing lift attempts."""
        return self._output

    def check_success(self) -> bool:
        return self._output.success

    def reset(self):
        super().reset()
        if self._reader is not None:
            self._reader.reset()
        self._prepared = False
        self._output = ValidatorOutput(success=False, progress=0.0, metrics={})
        self._lift_store.reset()
        for attempt in self._attempts.values():
            attempt.reset()
