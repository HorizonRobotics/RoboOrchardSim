# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.

"""One post-action measurement shared by positive and negative PnP rules."""

import math
from collections import defaultdict

from robo_orchard_sim.task_components.validators.checkers import (
    BothGripperOpenChecker,
    LiftChecker,
    ReachChecker,
    WithinXYChecker,
)
from robo_orchard_sim.task_components.validators.metrics import SceneMetrics
from robo_orchard_sim.task_components.validators.physical_entity import (
    entity_position,
    scene_name_of,
)
from robo_orchard_sim.task_components.validators.pnp_rubric import (
    PICK_ROLE,
    PLACE_ROLE,
)
from robo_orchard_sim.task_components.validators.role_scope import RoleScope


def _coordinates(vector):
    if vector is None:
        return None
    return [
        value if math.isfinite(value) else None for value in vector.tolist()
    ]


class ObservationFrame:
    """Memoize checker facts only within this frame, keyed by their inputs."""

    def __init__(
        self, env, env_idx, context, domain, reader, parameters, pairs
    ):
        self.env = env
        self.env_idx = env_idx
        self.baseline = context
        self.domain = domain
        self.raw = reader.evaluate(env, context, domain, env_idx=env_idx)
        self.distances = ReachChecker().distances(
            env, context, domain, env_idx
        )
        self.heights = {
            root: entity_position(env, root, env_idx)[2].clone()
            for root in domain.entities
            if isinstance(root, str)
        }
        self.within = {}
        by_source = defaultdict(list)
        for source, target in pairs:
            by_source[source].append(target)
        for source, targets in by_source.items():
            scope = RoleScope.from_role_members(
                {PICK_ROLE: (source,), PLACE_ROLE: targets}
            )
            self.within.update(
                WithinXYChecker(PICK_ROLE, PLACE_ROLE)
                .evaluate(env, context, scope, env_idx=env_idx)
                .binary["within_xy"]
            )
        self._contact_facts = {parameters: self.raw.unary}
        self._reach_facts = {}
        self._open_facts = {}
        self._snapshots = {}

    def _contacts(self, parameters):
        if parameters not in self._contact_facts:
            self._contact_facts[parameters] = (
                parameters.contact_checker()
                .metrics_from_evidence(self.raw.evidence)
                .unary
            )
        return self._contact_facts[parameters]

    def _reaches(self, threshold):
        if threshold not in self._reach_facts:
            self._reach_facts[threshold] = (
                ReachChecker(threshold)
                .classify(self.distances)
                .unary["reached"]
            )
        return self._reach_facts[threshold]

    def _opened(self, ratio):
        if ratio not in self._open_facts:
            self._open_facts[ratio] = (
                BothGripperOpenChecker(open_ratio=ratio)
                .evaluate(self.env, self.baseline, self.domain, self.env_idx)
                .global_values
            )
        return self._open_facts[ratio]

    def evidence(self, source):
        if source in self._snapshots:
            return self._snapshots[source]
        contacts = []
        for pair, samples in self.raw.evidence[source].items():
            contacts.append(
                {
                    "sensors": list(pair.sensor_names),
                    "fingers": [
                        {
                            "force_w": _coordinates(sample.force_w),
                            "point_w": _coordinates(sample.position_w),
                        }
                        for sample in samples
                    ],
                }
            )
        self._snapshots[source] = {
            "initial_height": float(
                self.baseline.init_state_of(source, self.env_idx)[2]
            ),
            "current_height": float(self.heights[source]),
            "filtered_contacts": contacts,
        }
        return self._snapshots[source]

    def metrics(
        self,
        parameters,
        baseline,
        scope,
        pairs,
        *,
        positive=False,
        placement=None,
        include_placement=True,
    ):
        """Compute lift against the baseline owned by the requesting rule."""
        names = {scene_name_of(entity) for entity in scope.entities}
        facts = {
            **self._contacts(parameters),
            "reached": self._reaches(parameters.reach_distance),
        }
        unary = {
            name: {
                key: flag
                for key, flag in values.items()
                if scene_name_of(key) in names
            }
            for name, values in facts.items()
            if not positive or name != "grasp_exited"
        }
        unary.update(
            LiftChecker(parameters.lift_height)
            .classify(
                {
                    root: self.heights[root]
                    for root in scope.entities_for_role(PICK_ROLE)
                },
                baseline,
                self.env_idx,
            )
            .unary
        )
        if not include_placement:
            return SceneMetrics(unary=unary)
        opened = self._opened(parameters.open_ratio)
        if placement is not None:
            observed = placement.evaluate(
                self.env, baseline, scope, env_idx=self.env_idx
            )
            return SceneMetrics(
                unary={**unary, **observed.unary},
                binary=observed.binary,
                global_values={**opened, **observed.global_values},
                values=observed.values,
            )
        return SceneMetrics(
            unary=unary,
            binary={"within_xy": {pair: self.within[pair] for pair in pairs}},
            global_values=opened,
        )
