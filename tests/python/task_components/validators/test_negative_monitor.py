# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.

"""CPU integration of the negative monitor with the bound PnP validator."""

import math
import sys
from types import SimpleNamespace

import pytest
import torch
from test_validator_contact import FingerSensor

from robo_orchard_sim.task_components.role_registry import (
    RoleRegistry,
    TargetRef,
)
from robo_orchard_sim.task_components.validators import checkers
from robo_orchard_sim.task_components.validators.base import (
    GripperRange,
    Validator,
)
from robo_orchard_sim.task_components.validators.context import (
    ValidatorContext,
    ValidatorRobotContext,
)
from robo_orchard_sim.task_components.validators.metrics import MetricStore
from robo_orchard_sim.task_components.validators.negative_scope import (
    NegativeScope,
    OperationPermissions,
)
from robo_orchard_sim.task_components.validators.negative_validator import (
    NegativeValidator,
)
from robo_orchard_sim.task_components.validators.pnp_rubric import (
    RigidPnPRubric,
)
from robo_orchard_sim.task_components.validators.role_scope import RoleScope

APPLE, BERRY, RED, BLUE = ROOTS = ("apple", "berry", "red_bowl", "blue_bowl")
BOWLS = (RED, BLUE)
ROLE_SCOPE = RoleScope.from_role_members(
    {"pick": (APPLE, BERRY), "place": BOWLS}
)
ROBOT = ValidatorRobotContext(
    robot_name="arm",
    gripper_body_groups=(("left", "right"),),
    gripper_joints=(GripperRange("jaw", 1.0, 0.0),),
    tcp_offsets=(("tcp", (0.0, 0.0, 0.0)),),
)


@pytest.fixture(autouse=True)
def usd_boxes(monkeypatch):
    """Supply USD local bounds; the real WithinXY checker transforms them."""
    usd = SimpleNamespace(TimeCode=SimpleNamespace(Default=lambda: 0))
    geom = SimpleNamespace(
        Boundable=lambda prim: prim,
        Xformable=lambda prim: prim,
        XformOp=SimpleNamespace(TypeScale="scale"),
        Tokens=SimpleNamespace(default_="default"),
    )
    monkeypatch.setitem(
        sys.modules, "pxr", SimpleNamespace(Usd=usd, UsdGeom=geom)
    )


class Scene(dict):
    def __init__(self):
        super().__init__()
        extent = SimpleNamespace(
            GetMin=lambda: (-0.1,) * 3, GetMax=lambda: (0.1,) * 3
        )
        box = SimpleNamespace(GetRange=lambda: extent)
        prim = SimpleNamespace(
            IsValid=lambda: True,
            GetOrderedXformOps=tuple,
            ComputeUntransformedBound=lambda time, purpose: box,
        )
        self.stage = SimpleNamespace(GetPrimAtPath=lambda path: prim)
        for origin, name in enumerate(ROOTS):
            state = torch.zeros(2, 13, dtype=torch.float64)
            state[:, 0] = origin
            state[:, 3] = 1.0
            self[name] = SimpleNamespace(
                cfg=SimpleNamespace(prim_path=f"/World/envs/env_.*/{name}"),
                data=SimpleNamespace(
                    root_state_w=state,
                    root_pos_w=state[:, :3],
                    root_quat_w=state[:, 3:7],
                    root_lin_vel_w=state[:, 7:10],
                    root_ang_vel_w=state[:, 10:],
                ),
            )
        self.arm = SimpleNamespace(
            body_pos_w=torch.full((2, 1, 3), -5.0, dtype=torch.float64),
            body_quat_w=torch.tensor(
                [[[1.0, 0.0, 0.0, 0.0]]] * 2, dtype=torch.float64
            ),
            joint_pos=torch.ones(2, 1),
        )
        self[ROBOT.robot_name] = SimpleNamespace(
            data=self.arm,
            find_bodies=lambda name: ([0], ["tcp"]),
            find_joints=lambda name: ([0], ["jaw"]),
        )
        self.fingers = (FingerSensor(), FingerSensor())
        for index, sensor in enumerate(self.fingers):
            self[f"sensors/gripper_contact_0_{index}"] = sensor

    def grasp(self, name, height, *, env_idx=0, receiver=None, opened=False):
        position = self[name].data.root_pos_w[env_idx]
        position[2] = height
        if receiver is not None:
            position[:2] = self[receiver].data.root_pos_w[env_idx, :2]
        self.arm.body_pos_w[env_idx, 0] = position
        self.arm.joint_pos[env_idx, 0] = float(opened)
        for sensor, sign in zip(self.fingers, (-1, 1), strict=True):
            sensor.data.force_matrix_w[env_idx].zero_()
            sensor.set_sample(
                name, 0 if opened else sign, sign * 0.02, env_idx
            )


class PnPLeaf:
    def __init__(self, dwell):
        self.rule = RigidPnPRubric(reach_dwell_steps=dwell)

    def rigid_pnp_rubric(self):
        return self.rule

    def build_validator(self, context):
        return self.rule.bound_validator(
            MetricStore(ROLE_SCOPE), context, None
        )


def bound_context(env, source, receiver):
    registry = RoleRegistry(num_envs=env.num_envs)
    for index in range(env.num_envs):
        registry.bind_one(index, "pick", TargetRef(source))
        registry.bind_one(index, "place", TargetRef(receiver))
    context = ValidatorContext(ROBOT, registry)
    context.capture_init_states(env, list(ROOTS))
    return context


class Replay:
    def __init__(
        self, sources=(APPLE,), dwell=1, *, receivers=None, leaf=None
    ):
        self.env = SimpleNamespace(scene=Scene(), num_envs=2)
        self.leaf = leaf or PnPLeaf(dwell)
        if receivers is None:
            receivers = (RED,) * len(sources)
        self.bindings = tuple(zip(sources, receivers, strict=True))
        permissions = tuple(
            OperationPermissions((source,), ((source, receiver),))
            if source
            else None
            for source, receiver in self.bindings
        )
        steps = [
            (
                self.leaf,
                {"pick": TargetRef(source), "place": TargetRef(receiver)},
            )
            if source
            else (None, {})
            for source, receiver in self.bindings
        ]
        self.monitor = NegativeValidator(
            NegativeScope(ROOTS, BOWLS, permissions), steps
        )
        self.activate(0)

    def activate(self, index):
        source, receiver = self.bindings[index]
        if source is None:
            self.monitor.activate(index, self.env, Validator([], []))
            return
        context = bound_context(self.env, source, receiver)
        self.positive = self.leaf.build_validator(context)
        if index == 0:
            self.monitor.prepare(self.env, context)
        self.monitor.activate(index, self.env, self.positive)

    def evaluate(self, step, env_idx=0):
        return self.monitor.evaluate(
            self.env, self.positive, action_step=step, env_idx=env_idx
        )


def operations(events):
    return [
        (event["reason"], event["source"], event["allowed"], event["actual"])
        for event in events
    ]


WRONG_BERRY = [("wrong_object_lifted", BERRY, APPLE, BERRY)]


@pytest.mark.parametrize("held", [APPLE, BERRY])
def test_monitor_repeated_action_step_counts_dwell_once(held):
    replay = Replay(dwell=3)
    replay.env.scene.grasp(held, 0.05)
    history = []
    for step in (1, 1, 1, 2, 3, 3):
        positive, events = replay.evaluate(step)
        history.append(
            (
                positive.metrics["criteria_reached"]["lift_pick"],
                operations(events),
            )
        )
    quiet = (False, [])
    completion = (True, []) if held == APPLE else (False, WRONG_BERRY)
    assert history == [
        quiet,
        quiet,
        quiet,
        quiet,
        completion,
        (held == APPLE, []),
    ]


def test_monitor_interleaved_envs_isolate_dwell_and_failure():
    replay = Replay(dwell=2)
    for env_idx in (0, 1):
        replay.env.scene.grasp(BERRY, 0.05, env_idx=env_idx)
    observed = []
    for env_idx, step in ((0, 1), (1, 1), (0, 2), (0, 3), (1, 2)):
        positive, events = replay.evaluate(step, env_idx)
        observed.append((positive.failed, operations(events)))
        if events:
            replay.monitor.confirm_failure(
                positive, events[0]["reason"], env_idx
            )
    assert observed == [
        (False, []),
        (False, []),
        (False, WRONG_BERRY),
        (True, []),
        (False, WRONG_BERRY),
    ]


@pytest.mark.parametrize(
    "gap", [False, True], ids=["adjacent", "after-non-pnp"]
)
def test_monitor_segment_transition_uses_segment_entry_baseline(gap):
    sources = (APPLE, None, BERRY) if gap else (APPLE, BERRY)
    replay = Replay(sources, dwell=2)
    scene = replay.env.scene
    scene.grasp(APPLE, 0.06)
    assert replay.evaluate(1)[1] == []
    if gap:
        replay.activate(1)
        scene.grasp(APPLE, 0.12)
    replay.activate(len(sources) - 1)
    observations = []
    heights = (0.12, 0.14, 0.16) if gap else (0.06, 0.06, 0.06)
    for step, height in enumerate(heights, 3 if gap else 2):
        scene.grasp(APPLE, height)
        _, events = replay.evaluate(step)
        observations.extend(
            (step, operations([event]), event["initial_height"])
            for event in events
        )
    assert observations == [
        (
            5 if gap else 2,
            [("wrong_object_lifted", APPLE, BERRY, APPLE)],
            0.12 if gap else 0.0,
        )
    ]


def test_monitor_wrong_bowl_matches_rebound_positive_completion_frame():
    replay = Replay(dwell=2)
    oracle_env = SimpleNamespace(scene=Scene(), num_envs=2)
    oracle = replay.leaf.build_validator(
        bound_context(oracle_env, APPLE, BLUE)
    )
    successes, violations = [], []
    for step in range(1, 6):
        if step > 1:
            for env in (replay.env, oracle_env):
                env.scene.grasp(
                    APPLE,
                    0.06,
                    receiver=BLUE if step >= 4 else None,
                    opened=step == 5,
                )
        original = oracle.evaluate(oracle_env)
        red, events = replay.evaluate(step)
        assert not red.success
        if original.success:
            successes.append(step)
        if events:
            assert operations(events) == [
                ("wrong_place_target", APPLE, RED, BLUE)
            ]
            violations.append(step)
    assert violations == successes == [5]


def test_within_xy_sampled_receiver_child_body_keeps_configured_bounds():
    scene = Scene()
    scene[RED].root_physx_view = SimpleNamespace(
        prim_paths=[f"/World/envs/env_0/{RED}/body"]
    )
    original = scene.stage.GetPrimAtPath(f"/World/envs/env_0/{RED}")
    original.GetOrderedXformOps = lambda: (
        SimpleNamespace(GetOpType=lambda: "scale", Get=lambda: (2, 1, 1)),
    )
    scene.stage.GetPrimAtPath = lambda path: (
        original
        if path == f"/World/envs/env_0/{RED}"
        else SimpleNamespace(IsValid=lambda: False)
    )
    scene[APPLE].data.root_pos_w[0] = scene[RED].data.root_pos_w[0]
    scene[APPLE].data.root_pos_w[0, 0] += 0.15
    scope = RoleScope.from_role_members({"pick": (APPLE,), "place": (RED,)})

    result = checkers.WithinXYChecker("pick", "place").evaluate(
        SimpleNamespace(scene=scene), None, scope
    )

    assert result.binary["within_xy"] == {(APPLE, RED): True}


def test_monitor_swapped_receiver_preserves_positive_placement_dwell(
    monkeypatch,
):
    class BoxBounds:
        def local_bounds(self, env, body, env_idx):
            extent = (
                env.scene[body].data.root_pos_w[env_idx].new_full((3,), 0.1)
            )
            return -extent, extent

        def bounds_in_frame(self, env, body, frame, env_idx):
            lower, upper = self.local_bounds(env, body, env_idx)
            offset = (
                env.scene[body].data.root_pos_w[env_idx]
                - env.scene[frame].data.root_pos_w[env_idx]
            )
            return lower + offset, upper + offset

    class GeometryLeaf(PnPLeaf):
        def build_validator(self, context):
            placement = (
                checkers.PlacementGeometryChecker("pick", "place"),
                checkers.StationaryChecker(),
            )
            return self.rule.bound_validator(
                MetricStore(ROLE_SCOPE),
                context,
                None,
                checker_suite=self.rule.measurements.suite(placement),
                articulated_dwell=2,
            )

    monkeypatch.setattr(checkers, "CollisionBodyBounds", BoxBounds)
    leaf = GeometryLeaf(1)
    replay = Replay(receivers=(BLUE,), leaf=leaf)
    oracle_env = SimpleNamespace(scene=Scene(), num_envs=2)
    oracle = leaf.build_validator(bound_context(oracle_env, APPLE, BLUE))
    oracle.evaluate(oracle_env)
    replay.evaluate(0)
    scores = []
    for step, (height, released) in enumerate(
        (
            (0.06, False),
            (0.5, True),
            (0.5, True),
            (0.0, False),
            (0.0, True),
            (0.0, True),
        ),
        1,
    ):
        for env in (oracle_env, replay.env):
            env.scene.grasp(
                APPLE,
                height,
                receiver=BLUE if step > 1 else None,
                opened=released,
            )
            env.scene[APPLE].data.root_lin_vel_w[0, 0] = 1.0
        original = oracle.evaluate(oracle_env)
        monitored, _ = replay.evaluate(step)
        scores.append(
            (
                original.metrics["criteria_ever_reached"],
                monitored.metrics["criteria_ever_reached"],
            )
        )
    assert scores == [(4, 4), (5, 5), (5, 5), (5, 5), (5, 5), (6, 6)]


@pytest.mark.parametrize(
    "release_before_switch", [False, True], ids=["carried", "released"]
)
def test_monitor_receiver_switch_only_flags_new_release(release_before_switch):
    replay = Replay((APPLE, APPLE), receivers=(RED, BLUE))
    scene = replay.env.scene
    scene.grasp(APPLE, 0.06)
    replay.evaluate(1)
    if release_before_switch:
        scene.grasp(APPLE, 0.0, receiver=RED, opened=True)
        output, events = replay.evaluate(2)
        assert (output.success, events) == (True, [])
    replay.activate(1)
    scene.grasp(APPLE, 0.0, receiver=RED, opened=True)
    _, events = replay.evaluate(3 if release_before_switch else 2)
    assert operations(events) == (
        []
        if release_before_switch
        else [("wrong_place_target", APPLE, BLUE, RED)]
    )


def test_monitor_wrong_place_repeated_release_requires_new_grasp():
    replay = Replay()
    scene = replay.env.scene
    releases = []
    actions = ("lift", "release", "close_empty", "release", "lift", "release")
    for step, action in enumerate(actions, 1):
        holding = action == "lift"
        scene.grasp(
            APPLE, 0.06 if holding else 0.0, receiver=BLUE, opened=not holding
        )
        if action == "close_empty":
            scene.arm.joint_pos.fill_(0)
        _, events = replay.evaluate(step)
        releases.extend((step, operation) for operation in operations(events))
    assert releases == [
        (2, ("wrong_place_target", APPLE, RED, BLUE)),
        (6, ("wrong_place_target", APPLE, RED, BLUE)),
    ]


@pytest.mark.parametrize("held", [APPLE, BERRY])
def test_monitor_three_centimeter_lift_requires_strictly_greater_height(held):
    replay = Replay()
    history = []
    for step, height in enumerate((0.03, math.nextafter(0.03, math.inf)), 1):
        replay.env.scene.grasp(held, height)
        positive, events = replay.evaluate(step)
        history.append(
            (
                positive.metrics["criteria_met_now"]["lift_pick"],
                operations(events),
            )
        )
    assert history == [
        (False, []),
        (True, []) if held == APPLE else (False, WRONG_BERRY),
    ]


@pytest.mark.parametrize(
    ("target_bowl", "expect_violation"),
    [(RED, False), (BLUE, True)],
    ids=["allowed-bowl", "disallowed-bowl"],
)
def test_monitor_multi_source_tracks_non_first_valid_pick_placement(
    target_bowl, expect_violation
):
    """Non-first valid pick must trigger wrong_place_target on invalid bowl."""
    from robo_orchard_sim.task_components.logic_mode import (
        LogicPlacePairSelector,
        LogicStageSelector,
    )
    from robo_orchard_sim.task_components.validators.counterfactual import (
        CounterfactualStageSpec,
        CounterfactualStageTracker,
    )

    env = SimpleNamespace(scene=Scene(), num_envs=2)

    class LogicPnPLeaf(PnPLeaf):
        def build_validator(self, context):
            store = MetricStore(ROLE_SCOPE)
            tracker = CounterfactualStageTracker(
                metric_store=store,
                role_id="pick",
                stages=(
                    CounterfactualStageSpec("reach", ("reached",), 1),
                    CounterfactualStageSpec("contact", ("contacted",)),
                    CounterfactualStageSpec("grasp", ("grasped",)),
                    CounterfactualStageSpec("lift", ("lifted", "grasped")),
                ),
            )
            return Validator(
                context=context,
                checker_suite=self.rule.measurements.suite(),
                metric_store=store,
                criteria=[
                    LogicStageSelector(
                        tracker=tracker,
                        context=context,
                        role_id="pick",
                        stage="reach",
                    ),
                    (
                        LogicStageSelector(
                            tracker=tracker,
                            context=context,
                            role_id="pick",
                            stage="contact",
                        ),
                        [0],
                    ),
                    (
                        LogicStageSelector(
                            tracker=tracker,
                            context=context,
                            role_id="pick",
                            stage="grasp",
                        ),
                        [1],
                    ),
                    (
                        LogicStageSelector(
                            tracker=tracker,
                            context=context,
                            role_id="pick",
                            stage="lift",
                        ),
                        [2],
                    ),
                    (
                        LogicPlacePairSelector(
                            tracker=tracker,
                            metric_store=store,
                            context=context,
                        ),
                        [3],
                    ),
                ],
                criteria_name=["reach", "contact", "grasp", "lift", "place"],
            )

    leaf = LogicPnPLeaf(dwell=1)
    permissions = (
        OperationPermissions(
            (APPLE, BERRY),
            ((APPLE, RED), (BERRY, RED)),
        ),
    )
    registry = RoleRegistry(num_envs=env.num_envs)
    for idx in range(env.num_envs):
        registry.bind_many(idx, "pick", [TargetRef(APPLE), TargetRef(BERRY)])
        registry.bind_one(idx, "place", TargetRef(RED))
    context = ValidatorContext(ROBOT, registry)
    context.capture_init_states(env, list(ROOTS))
    positive = leaf.build_validator(context)
    steps = [
        (
            leaf,
            {
                "pick": (TargetRef(APPLE), TargetRef(BERRY)),
                "place": TargetRef(RED),
            },
        )
    ]
    monitor = NegativeValidator(
        NegativeScope(ROOTS, BOWLS, permissions), steps
    )
    monitor.prepare(env, context)
    monitor.activate(0, env, positive)

    # Lift the SECOND valid pick target (BERRY), then release into target_bowl.
    env.scene.grasp(BERRY, 0.06)
    _, lift_events = monitor.evaluate(env, positive, action_step=1)
    assert operations(lift_events) == []

    env.scene.grasp(BERRY, 0.0, receiver=target_bowl, opened=True)
    pos_out, place_events = monitor.evaluate(env, positive, action_step=2)
    expected = (
        [("wrong_place_target", BERRY, RED, BLUE)] if expect_violation else []
    )
    assert operations(place_events) == expected
    assert pos_out.success is (not expect_violation)
