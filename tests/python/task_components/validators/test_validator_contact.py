# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.

"""Observable contact facts from filtered finger sensors, without Isaac."""

from types import SimpleNamespace

import pytest
import torch

from robo_orchard_sim.task_components.validators.checkers import ContactChecker
from robo_orchard_sim.task_components.validators.role_scope import RoleScope


class FingerSensor:
    def __init__(self, missing=None):
        self.cfg = SimpleNamespace(filter_prim_paths_expr=[])
        self.contact_physx_view = SimpleNamespace(filter_paths=[[]])
        self.missing = missing

    def _initialize_impl(self):
        paths = list(reversed(self.cfg.filter_prim_paths_expr))
        if self.missing == "path":
            paths.pop()
        self.contact_physx_view.filter_paths = [paths]
        forces = torch.zeros(2, 1, len(paths), 3)
        self.data = SimpleNamespace(
            force_matrix_w=forces,
            contact_pos_w=torch.full_like(forces, torch.nan),
            net_forces_w=torch.ones(2, 1, 3),
        )
        if self.missing == "column":
            self.data.force_matrix_w = forces[:, :, :-1]
        if self.missing == "points":
            self.data.contact_pos_w = None

    def set_sample(self, target, force, point, env_idx=0):
        path = f"/World/envs/env_{env_idx}/{target}"
        column = self.contact_physx_view.filter_paths[0].index(path)
        self.data.force_matrix_w[env_idx, 0, column, 0] = force
        self.data.contact_pos_w[env_idx, 0, column] = torch.tensor(
            [point, 0.0, 0.0]
        )


def contact_scene(*, arms=1):
    scope = RoleScope.from_entities(("apple", "basket"))
    scene = {
        target: SimpleNamespace(
            cfg=SimpleNamespace(prim_path=f"/World/envs/env_.*/{target}")
        )
        for target in scope.entities
    }
    fingers = [(FingerSensor(), FingerSensor()) for _ in range(arms)]
    for arm, pair in enumerate(fingers):
        for side, sensor in enumerate(pair):
            scene[f"sensors/gripper_contact_{arm}_{side}"] = sensor
    context = SimpleNamespace(
        robot=SimpleNamespace(gripper_body_groups=(("left", "right"),) * arms)
    )
    return SimpleNamespace(scene=scene, num_envs=2), context, scope, fingers


class ForceOnlyData:
    def __init__(self, forces):
        self.force_matrix_w = forces

    @property
    def contact_pos_w(self):
        raise AssertionError("A force-only decision must not read points")


def test_contact_unprepared_low_forces_preserve_force_only_metrics():
    env, context, scope, fingers = contact_scene()
    checker = ContactChecker()
    checker.evaluate(env, context, scope)
    for finger in fingers[0]:
        finger.data = ForceOnlyData(finger.data.force_matrix_w)
    assert checker.evaluate(env, context, scope).unary == {
        "contacted": {"apple": False, "basket": False},
        "grasped": {"apple": False, "basket": False},
    }


@pytest.mark.parametrize(
    ("force", "point", "expected"),
    [
        (0.0, float("nan"), (True, False, True)),
        (-1.0, float("nan"), (True, False, True)),
        (1.0, float("nan"), (True, False, False)),
        (1.0, 0.02, (True, True, False)),
    ],
    ids=["one-side", "parallel", "missing", "held"],
)
def test_contact_multiple_grippers_exit_requires_all_pairs(
    force, point, expected
):
    env, context, scope, fingers = contact_scene(arms=2)
    checker = ContactChecker()
    checker.prepare(env, context, scope)
    fingers[0][0].set_sample("apple", -1.0, -0.02)
    fingers[0][1].set_sample("apple", force, point)
    fingers[1][1].set_sample("apple", 1.0, 0.02)
    fingers[1][0].set_sample("basket", -1.0, -0.02)
    unary = checker.evaluate(env, context, scope).unary
    names = ("contacted", "grasped", "grasp_exited")
    assert tuple(unary[name]["apple"] for name in names) == expected
    assert tuple(unary[name]["basket"] for name in names) == (
        True,
        False,
        True,
    )


@pytest.mark.parametrize("missing", ["sensor", "path", "column", "points"])
def test_contact_prepare_missing_sensor_evidence_reports_error(missing):
    env, context, scope, _ = contact_scene()
    name = "sensors/gripper_contact_0_1"
    if missing == "sensor":
        del env.scene[name]
    else:
        env.scene[name] = FingerSensor(missing)
    with pytest.raises((ValueError, RuntimeError, KeyError), match=name):
        ContactChecker().prepare(env, context, scope)
