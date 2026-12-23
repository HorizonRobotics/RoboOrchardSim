# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.

"""One rigid pick-and-place rubric for scoring and forbidden operations."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from robo_orchard_sim.task_components.validators.base import Validator
from robo_orchard_sim.task_components.validators.checkers import (
    DEFAULT_GRIPPER_OPEN_RATIO,
    BothGripperOpenChecker,
    ContactChecker,
    LiftChecker,
    ReachChecker,
    SceneCheckerSuite,
    WithinXYChecker,
)
from robo_orchard_sim.task_components.validators.metrics import (
    AllMetricSelector,
    BoundRoleMetricSelector,
    BoundRolePairMetricSelector,
    DwellMetricSelector,
    EntityMetricSelector,
    EntityPairMetricSelector,
    NotMetricSelector,
)

PICK_ROLE = "pick"
PLACE_ROLE = "place"
DEFAULT_REACH_DWELL_STEPS = 15
PNP_STAGES = (
    "reach_pick",
    "contact_pick",
    "grasp_pick",
    "lift_pick",
    "reach_place",
    "place_within_xy",
)


def rigid_release_selector(
    within_xy: Callable, contacted: Callable
) -> AllMetricSelector:
    """Require a rigid item to be within XY and free of gripper contact."""
    return AllMetricSelector((within_xy, NotMetricSelector(contacted)))


@dataclass(frozen=True)
class PnPMeasurements:
    """Checker parameters, independent of selector history and dwell."""

    reach_distance: float = 0.2
    contact_force: float = 0.1
    min_opposition_deg: float = 120.0
    min_inward_cosine: float = 0.3
    lift_height: float = 0.03
    open_ratio: float = DEFAULT_GRIPPER_OPEN_RATIO

    def contact_checker(self):
        return ContactChecker(
            self.contact_force, self.min_opposition_deg, self.min_inward_cosine
        )

    def suite(self, placement=None):
        return PnPCheckerSuite(self, placement)

    def pick_suite(self):
        return SceneCheckerSuite(
            (
                ReachChecker(self.reach_distance),
                self.contact_checker(),
                LiftChecker(self.lift_height),
            )
        )


class PnPCheckerSuite(SceneCheckerSuite):
    """Expose the positive placement checkers to shared observation."""

    def __init__(self, measurements, placement):
        self.custom_placement = (
            None if placement is None else SceneCheckerSuite(placement)
        )
        super().__init__(
            (
                ReachChecker(measurements.reach_distance),
                measurements.contact_checker(),
                LiftChecker(measurements.lift_height, role_id=PICK_ROLE),
                self.custom_placement
                or WithinXYChecker(PICK_ROLE, PLACE_ROLE),
                BothGripperOpenChecker(open_ratio=measurements.open_ratio),
            )
        )


@dataclass(frozen=True)
class RigidPnPRubric:
    """Create independent selectors with the original dependencies."""

    reach_dwell_steps: int
    measurements: PnPMeasurements = PnPMeasurements()

    def _validator(self, unary, within, released, **runtime):
        grasped = unary(metric="grasped")
        criteria = [
            DwellMetricSelector(
                unary(metric="reached"), self.reach_dwell_steps
            ),
            (unary(metric="contacted"), [0]),
            (grasped, [1]),
            (AllMetricSelector((unary(metric="lifted"), grasped)), [2]),
        ]
        if within is not None:
            criteria.extend(((within, [3]), (released, [4])))
        return Validator(
            criteria=criteria,
            criteria_name=list(PNP_STAGES[: len(criteria)]),
            **runtime,
        )

    @staticmethod
    def _bound_pick_selector(store, context):
        return partial(
            BoundRoleMetricSelector,
            metric_store=store,
            context=context,
            role_id=PICK_ROLE,
        )

    def bound_pick_validator(self, store, context):
        """Score the live pick binding without any placement criteria."""
        return self._validator(
            self._bound_pick_selector(store, context),
            None,
            None,
            metric_store=store,
            checker_suite=self.measurements.pick_suite(),
            context=context,
        )

    def bound_validator(
        self,
        store,
        context,
        place_resolver,
        *,
        checker_suite=None,
        articulated_dwell=None,
    ):
        """Score live bindings, retaining the articulated receiver gate."""
        unary = self._bound_pick_selector(store, context)
        pair = partial(
            BoundRolePairMetricSelector,
            metric_store=store,
            context=context,
            subject_role=PICK_ROLE,
            object_role=PLACE_ROLE,
            object_entities_resolver=place_resolver,
        )
        within = pair(metric="within_xy")
        contacted = unary(metric="contacted")
        released = (
            rigid_release_selector(within, contacted)
            if articulated_dwell is None
            else pair(
                metric="placement_geometry",
                gate=NotMetricSelector(contacted),
                dwell_steps=articulated_dwell,
            )
        )
        return self._validator(
            unary,
            within,
            released,
            metric_store=store,
            checker_suite=checker_suite or self.measurements.suite(),
            context=context,
        )

    def attempt(self, store, source, container=None):
        """Score a fixed physical candidate without rebinding task roles."""
        unary = partial(
            EntityMetricSelector, metric_store=store, entity_id=source
        )
        if container is None:
            return self._validator(unary, None, None)
        within = EntityPairMetricSelector(
            metric_store=store,
            subject_id=source,
            object_id=container,
            metric="within_xy",
        )
        return self._validator(
            unary,
            within,
            rigid_release_selector(within, unary(metric="contacted")),
        )
