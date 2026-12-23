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

"""Evaluator integration with real scope, monitor and positive PnP rubrics."""

import json
import sys
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import pytest
import torch
import yaml
from test_evaluator import (
    TestEvaluator as RuntimeHarness,
    _ClearableQueueChunkPolicy,
    _QueueSingleStepPolicy,
    _StepState,
    _StubAsset,
    _StubEmbodiment,
    _StubManipulatorProfile,
    _StubOrchardEnv,
    _StubRecordManager,
    _StubRobotInfo,
    _StubStepEnv,
)

from robo_orchard_sim.orchard_env.task_spec import RoleSpec
from robo_orchard_sim.orchard_env.task_templates.composite_params import (
    CompositeTaskParams,
)
from robo_orchard_sim.orchard_env.task_templates.composite_task import (
    CompositeStep,
    CompositeTask,
)
from robo_orchard_sim.pipeline.evaluator import EvaluatorCfg
from robo_orchard_sim.pipeline.evaluator.execution import write_json_atomic
from robo_orchard_sim.task_components.role_registry import TargetRef
from robo_orchard_sim.task_components.validators import pnp_rubric, utils
from robo_orchard_sim.task_components.validators.base import Validator
from robo_orchard_sim.task_components.validators.metrics import MetricStore
from robo_orchard_sim.task_components.validators.physical_entity import (
    SceneJointKey,
)
from robo_orchard_sim.task_components.validators.role_scope import RoleScope

CARROT, BANANA, PLATE, BASKET = (
    f"objects/{name}" for name in ("carrot", "banana", "plate", "basket")
)
ORIGINS = {CARROT: 0.0, BANANA: 0.5, PLATE: 1.0, BASKET: 2.0}
BOTTOM_DRAWER = SceneJointKey("objects/drawer", "bottom")


@dataclass(frozen=True)
class RigidSpec:
    scene_name: str
    uuid: str
    asset_tags: tuple[str, ...] | None = None


class ReplayLeaf:
    evaluation_criteria_names = pnp_rubric.PNP_STAGES
    instruction = None
    roles = {role: RoleSpec(description=role) for role in ("pick", "place")}

    def __init__(self, source, specs, *, receiver=PLATE, pick_candidates=None):
        self.bindings = {
            "pick": TargetRef(source),
            "place": TargetRef(receiver),
        }
        self.candidates = {
            "pick": [TargetRef(name) for name in pick_candidates or [source]],
            "place": [TargetRef(receiver)],
        }
        self.assets = SimpleNamespace(
            by_role=lambda role: [specs[receiver]] if role == "place" else []
        )

    def get_role_candidates(self, role_id, *, swap=False):
        return self.candidates[role_id]

    def build_subtask_queue(self, seed, num_rounds):
        return [
            {"pick": pick, "place": self.bindings["place"]}
            for pick in self.candidates["pick"][:num_rounds]
        ]

    def get_operable_scene_names(self):
        return [
            ref.scene_name for refs in self.candidates.values() for ref in refs
        ]

    def rigid_pnp_rubric(self):
        return pnp_rubric.RigidPnPRubric(reach_dwell_steps=1)

    def build_validator(self, context):
        scope = RoleScope.from_role_targets(self.candidates)
        validator = self.rigid_pnp_rubric().bound_validator(
            MetricStore(scope), context, None
        )
        validator.fixed_horizon = self.fixed_horizon
        return validator


class ContextFreeLeaf:
    evaluation_criteria_names = ("completed",)
    instruction = None
    roles = {}

    def get_operable_scene_names(self):
        return ["actor_a"]

    def build_validator(self, context):
        return Validator(
            criteria=[lambda env: True], criteria_name=["completed"]
        )


class ReplayExclusion(ContextFreeLeaf):
    bindings = {}

    def __init__(self, excluded, excluded_joints=None):
        self.excluded = excluded
        self.excluded_joints = excluded_joints

    def get_operable_scene_names(self):
        return [CARROT, BANANA, PLATE, BASKET]

    def build_validator(self, context):
        from robo_orchard_sim.orchard_env.task_templates import exclusion_score

        return exclusion_score.ExclusionValidator(
            ((CARROT, BASKET), (PLATE, BASKET)),
            self.excluded,
            context=context,
            excluded_joints=self.excluded_joints,
        )


class ReplayPick:
    evaluation_criteria_names = pnp_rubric.PNP_STAGES[:4]
    instruction = None
    roles = {"pick": RoleSpec(description="pick")}

    def __init__(self, names):
        self.candidates = [TargetRef(name) for name in names]
        self.bindings = {"pick": self.candidates[0]}

    def get_role_candidates(self, role_id, *, swap=False):
        return self.candidates

    def get_operable_scene_names(self):
        return [ref.scene_name for ref in self.candidates]

    def rigid_pick_rubric(self):
        return pnp_rubric.RigidPnPRubric(reach_dwell_steps=1)

    def build_validator(self, context):
        scope = RoleScope.from_role_targets({"pick": self.candidates})
        validator = self.rigid_pick_rubric().bound_pick_validator(
            MetricStore(scope), context
        )
        validator.fixed_horizon = self.fixed_horizon
        return validator


class ReplayEmbodiment(_StubEmbodiment):
    def get_robot_info_cfgs(self):
        profile = _StubManipulatorProfile("tcp", ("jaw",), ("left", "right"))
        return {"arm": _StubRobotInfo(profile, [1.0], [0.0])}


class ReplayFinger:
    def __init__(self):
        self.cfg = SimpleNamespace(filter_prim_paths_expr=[])
        self.contact_physx_view = SimpleNamespace(filter_paths=[[]])

    def _initialize_impl(self):
        paths = self.cfg.filter_prim_paths_expr
        self.contact_physx_view = SimpleNamespace(filter_paths=[paths])
        forces = torch.zeros(1, 1, len(paths), 3)
        self.data = SimpleNamespace(
            force_matrix_w=forces, contact_pos_w=torch.zeros_like(forces)
        )

    def hold(self, names, sign):
        if not self.cfg.filter_prim_paths_expr:
            return
        self.data.force_matrix_w.zero_()
        for name in names:
            column = self.cfg.filter_prim_paths_expr.index(
                f"/World/envs/env_0/{name}"
            )
            self.data.force_matrix_w[0, 0, column, 0] = sign
            self.data.contact_pos_w[0, 0, column, 0] = sign * 0.02


class ReplayScene(dict):
    pass


class ReplayEnv(_StubStepEnv):
    def __init__(
        self,
        frames,
        *,
        overlap=False,
        done=False,
        episodes=1,
        lift_height=0.1,
        placements_by_step=None,
        drawer_by_step=None,
    ):
        super().__init__(
            [
                [
                    _StepState(terminated=done and index == len(frames) - 1)
                    for index in range(len(frames))
                ]
                for _ in range(episodes)
            ]
        )
        self.frames = frames
        self.lift_height = lift_height
        self.placements_by_step = placements_by_step or {}
        self.drawer_by_step = drawer_by_step or {}
        self.scene = ReplayScene(
            {name: self.scene[name] for name in self.scene.keys()}
        )
        if self.drawer_by_step:
            self.scene[BOTTOM_DRAWER.scene_name] = SimpleNamespace(
                find_joints=lambda name: ([0], [BOTTOM_DRAWER.joint_name]),
                data=SimpleNamespace(
                    joint_pos=torch.zeros((1, 1)),
                    joint_pos_limits=torch.tensor([[[0.0, 0.2]]]),
                ),
            )
        self.scene.rigid_objects = {}
        for name, origin in ORIGINS.items():
            state = torch.zeros(1, 13)
            state[0, 0] = (
                ORIGINS[PLATE] if overlap and name == BASKET else origin
            )
            state[0, 3] = 1.0
            asset = _StubAsset(state, uuid=name)
            asset.cfg.prim_path = f"/World/envs/env_.*/{name}"
            self.scene[name] = self.scene.rigid_objects[name] = asset
        self.scene.stage = SimpleNamespace(
            GetPrimAtPath=lambda path: SimpleNamespace(
                GetAttribute=lambda attr: SimpleNamespace(
                    Get=lambda: attr == "physics:rigidBodyEnabled"
                )
            )
        )
        self.robot = SimpleNamespace(
            find_bodies=lambda name: ([0], [name]),
            find_joints=lambda name: ([0], [name]),
            data=SimpleNamespace(
                body_pos_w=torch.zeros(1, 1, 3),
                body_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
                joint_pos=torch.zeros(1, 1),
            ),
        )
        self.scene[ReplayEmbodiment.scene_name] = self.robot
        self.fingers = [ReplayFinger(), ReplayFinger()]
        for index, finger in enumerate(self.fingers):
            self.scene[f"sensors/gripper_contact_0_{index}"] = finger
        self.initial_poses = {
            name: self.scene[name].data.root_pos_w.clone() for name in ORIGINS
        }

    def reset(self, **kwargs):
        for name, pose in self.initial_poses.items():
            self.scene[name].data.root_pos_w.copy_(pose)
        for finger in self.fingers:
            finger.hold((), 0)
        self.robot.data.joint_pos.fill_(1.0)
        self.robot.data.body_pos_w.fill_(10.0)
        return super().reset(**kwargs)

    def step(self, action=None, *, record=True):
        result = super().step(action, record=record)
        if action is None:
            return result
        source, receiver = self.frames[self.current_step - 1]
        sources = (
            source
            if isinstance(source, tuple)
            else ((source,) if source else ())
        )
        held = sources if receiver is None else ()
        for finger, sign in zip(self.fingers, (-1, 1), strict=True):
            finger.hold(held, sign)
        self.robot.data.joint_pos.fill_(float(not held))
        if not sources:
            self.robot.data.body_pos_w.fill_(10.0)
        for name in sources:
            position = self.scene[name].data.root_pos_w[0]
            if receiver is not None:
                position[0] = self.scene[receiver].data.root_pos_w[0, 0]
            elif len(sources) > 1:
                position[0] = self.scene[sources[0]].data.root_pos_w[0, 0]
            position[2] = self.lift_height if held else 0.0
            self.robot.data.body_pos_w[0, 0] = position
        for name in self.placements_by_step.get(self.current_step, ()):
            self.scene[name].data.root_pos_w[0, 0] = self.scene[
                BASKET
            ].data.root_pos_w[0, 0]
        if self.current_step in self.drawer_by_step:
            drawer = self.scene[BOTTOM_DRAWER.scene_name]
            drawer.data.joint_pos[0, 0] = self.drawer_by_step[
                self.current_step
            ]
        return result


@pytest.fixture
def replay(monkeypatch, tmp_path):
    prefix = "robo_orchard_sim.orchard_env"
    monkeypatch.setitem(
        sys.modules,
        f"{prefix}.assets",
        SimpleNamespace(
            RigidObjectSpec=RigidSpec,
            ArticulationSpec=type("Articulation", (), {}),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        f"{prefix}.task_templates.place_a2b_task",
        SimpleNamespace(
            PlaceA2BTask=ReplayLeaf, PICK_ROLE="pick", PLACE_ROLE="place"
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "robo_orchard_sim.ext.envs.managers.record",
        SimpleNamespace(ManualRecordControllerCfg=SimpleNamespace),
    )
    monkeypatch.setattr(
        utils,
        "is_object_center_in_obb",
        lambda stage, path, pose, point, idx_env: bool(
            abs(point[0] - pose[idx_env, 0]) < 0.1
        ),
    )

    def run(
        leaves,
        frames,
        *,
        chunk=False,
        overlap=False,
        done=False,
        standalone=False,
        pure_pick=False,
        excluded=(),
        placements_by_step=None,
        drawer_by_step=None,
        lift_height=0.1,
        fixed_horizon_source=None,
        receivers=None,
        **settings,
    ):
        episodes = settings.get("episode_num", 1)
        env = ReplayEnv(
            frames,
            overlap=overlap,
            done=done,
            episodes=episodes,
            lift_height=lift_height,
            placements_by_step=placements_by_step,
            drawer_by_step=drawer_by_step,
        )
        specs = {name: RigidSpec(name, name) for name in ORIGINS}
        steps = []
        nodes = []
        for index, source in enumerate(
            leaves[:1] if standalone else leaves, 1
        ):
            if excluded:
                excluded_joints = (
                    {BOTTOM_DRAWER: (-0.01, 0.01)} if drawer_by_step else None
                )
                task = ReplayExclusion(excluded, excluded_joints)
                task_type = "exclusion"
            elif pure_pick:
                task = ReplayPick(leaves)
                task_type = "pick_category"
            elif source:
                task = ReplayLeaf(
                    source,
                    specs,
                    receiver=receivers[index - 1] if receivers else PLATE,
                    pick_candidates=leaves if standalone else None,
                )
                task_type = "place_a2b"
            else:
                task = ContextFreeLeaf()
                task_type = "affordance"
            if source:
                task.fixed_horizon = source == fixed_horizon_source
            node = dict(
                id=f"step_{index}",
                instruction=f"run step {index}",
                task_type=task_type,
                role_bindings=task.bindings if source else {},
            )
            steps.append(CompositeStep(**node, task=task))
            nodes.append(node)
        orchard = _StubOrchardEnv(env, [], embodiment=ReplayEmbodiment())
        orchard.scene = SimpleNamespace(object_specs=specs)
        path = None
        if standalone:
            orchard.task = steps[0].task
        else:
            params = CompositeTaskParams(
                full_instruction="run all steps", subtask_queue=nodes
            )
            orchard.task = CompositeTask(params=params, steps=tuple(steps))
            path = tmp_path / "composite.yaml"
            path.write_text(
                yaml.safe_dump(
                    {"task": {"params": params.model_dump(mode="json")}}
                )
            )
        RuntimeHarness().patch_runtime(monkeypatch, tasks=[orchard])
        from robo_orchard_sim.pipeline.evaluator import evaluator as module

        registry = SimpleNamespace(
            get_meta=lambda name: SimpleNamespace(
                tags={"is_container"} if name in (PLATE, BASKET) else set()
            )
        )
        monkeypatch.setattr(
            module, "_create_asset_registry", lambda asset_root: registry
        )
        cfg = EvaluatorCfg(
            task_name=steps[0].task_type if standalone else "composite",
            task_config_path=str(path) if path is not None else None,
            asset_root="/assets",
            record_dir=str(tmp_path / "records"),
            max_steps=settings.pop("max_steps", len(frames)),
            negative_validation=settings.pop("negative_validation", True),
            **settings,
        )
        result = cfg().evaluate(
            _ClearableQueueChunkPolicy() if chunk else _QueueSingleStepPolicy()
        )
        out = tmp_path / "eval_result.json"
        write_json_atomic(out, asdict(result))
        results = json.loads(out.read_text())["episode_results"]
        return (results if episodes > 1 else results[0]), env

    return run


@pytest.fixture(params=["off", "accepted", "dropped"])
def recorder(request, monkeypatch):
    mode = request.param
    submitted = []
    original = _StubRecordManager.record_step

    def submit(manager, observations, *, step_count, final):
        if final:
            submitted.append(manager.step_user_data["data"].copy())
            if mode == "dropped":
                return False
        return original(
            manager, observations, step_count=step_count, final=final
        )

    monkeypatch.setattr(_StubRecordManager, "record_step", submit)
    return mode, submitted


def assert_terminal_recording(recorder, episode, env):
    mode, submitted = recorder
    report = episode["metrics"]["negative_validation"]
    assert episode["metrics"].get("recording_error") == (
        "terminal_frame_dropped" if mode == "dropped" else None
    )
    if mode == "off":
        assert submitted == []
        return
    metadata = env.record_manager.recorded_episodes[0]["meta_dict"]
    (terminal,) = submitted
    assert [
        (
            data["task_progress"],
            json.loads(json.dumps(data["negative_validation"])),
        )
        for data in (terminal, metadata)
    ] == [(episode["progress"], report)] * 2
    assert len(env.record_manager.recorded_steps) == episode["steps"] - (
        mode == "dropped"
    )


@pytest.mark.parametrize(
    ("placed_count", "placement_step", "negative_validation"),
    [
        pytest.param(2, 15, False, id="all-goals-monitor-off"),
        pytest.param(2, 15, True, id="all-goals-monitor-on"),
        pytest.param(1, 15, False, id="partial-goals"),
        pytest.param(2, 1, False, id="goals-achieved-early"),
    ],
)
def test_exclusion_forbidden_lift_with_placements_fails_at_violation(
    replay, placed_count, placement_step, negative_validation
):
    lead_in = [(None, None)] if placement_step == 1 else []
    violation_step = len(lead_in) + 15
    episode, env = replay(
        [CARROT],
        lead_in + [(BANANA, None)] * 15 + [(BANANA, BASKET)],
        excluded=(BANANA,),
        placements_by_step={placement_step: (CARROT, PLATE)[:placed_count]},
        standalone=True,
        chunk=True,
        negative_validation=negative_validation,
        enable_recording=False,
    )

    assert (
        episode["success"],
        episode["stop_reason"],
        episode["progress"],
        sum(episode["metrics"]["criteria_reached"].values()),
        episode["steps"],
        len(env.step_calls),
        episode["metrics"]["exclusion"]["failure_reason"],
        tuple(episode["metrics"]["exclusion"]["objects"]),
    ) == (
        False,
        "validator_failure",
        0.0,
        placed_count,
        violation_step,
        violation_step,
        "excluded_object_lifted",
        (BANANA,),
    )


def test_exclusion_forbidden_lift_records_terminal_frame(replay):
    _, env = replay(
        [CARROT],
        [(BANANA, None)] * 15 + [(BANANA, BASKET)],
        excluded=(BANANA,),
        placements_by_step={1: (CARROT, PLATE)},
        standalone=True,
        chunk=True,
        enable_recording=True,
    )

    terminal = env.record_manager.recorded_steps[-1]
    assert (
        terminal["observations"]["step"],
        terminal["step"]["data"]["task_progress"],
    ) == (15, 0.0)


@pytest.mark.parametrize(
    ("excluded", "tail"),
    [
        pytest.param((BANANA,), [(BANANA, BASKET)], id="released-early"),
        pytest.param(
            (BANANA, BASKET), [(BASKET, None)] * 14, id="different-root"
        ),
    ],
)
def test_exclusion_incomplete_lift_attempts_reach_step_limit(
    replay, excluded, tail
):
    frames = [(BANANA, None)] * 14 + tail
    episode, _ = replay(
        [CARROT],
        frames,
        excluded=excluded,
        standalone=True,
        negative_validation=False,
    )
    assert (episode["stop_reason"], episode["steps"]) == (
        "max_steps",
        len(frames),
    )


@pytest.mark.parametrize("released", [False, True], ids=["held", "released"])
def test_exclusion_early_placement_after_push_is_scored_at_step_limit(
    replay, released
):
    frames = [(None, None)] + [(BANANA, BASKET)] * 16
    frames += [(CARROT, None), (CARROT, BASKET if released else None)]
    episode, _ = replay(
        [CARROT],
        frames,
        excluded=(BANANA,),
        placements_by_step={1: (CARROT, PLATE)},
        standalone=True,
        negative_validation=False,
    )

    assert (
        episode["steps"],
        episode["stop_reason"],
        episode["success"],
        episode["progress"],
    ) == (len(frames), "max_steps", released, 1.0 if released else 0.5)


@pytest.mark.parametrize("max_steps", [2, 3])
def test_exclusion_drawer_outside_allowed_range_zeroes_progress(
    replay, max_steps
):
    episode, _ = replay(
        [CARROT],
        [(None, None)] * 3,
        excluded=(BANANA,),
        placements_by_step={1: (CARROT, PLATE)},
        drawer_by_step={2: 0.125, 3: 0.0},
        standalone=True,
        max_steps=max_steps,
    )

    assert (
        episode["steps"],
        episode["stop_reason"],
        episode["success"],
        episode["progress"],
        episode["metrics"].get("exclusion"),
    ) == (
        2,
        "validator_failure",
        False,
        0.0,
        {
            "failure_reason": "excluded_joint_out_of_range",
            "joints": [
                {
                    "role": "exclude",
                    "scene_name": BOTTOM_DRAWER.scene_name,
                    "joint": BOTTOM_DRAWER.joint_name,
                    "position": 0.125,
                    "position_range": [-0.01, 0.01],
                    "reached": False,
                }
            ],
        },
    )


def test_evaluator_wrong_place_at_terminal_step_persists_violation(
    replay, recorder, capsys
):
    frames = [(None, None)] * 35 + [(CARROT, None), (CARROT, BASKET)]
    episode, env = replay(
        [None, CARROT, None],
        frames,
        done=True,
        subtask_max_steps=[None, 36, None],
        enable_recording=recorder[0] != "off",
    )
    report = episode["metrics"]["negative_validation"]
    first, current, future = episode["metrics"]["subtasks"]
    assert (
        len(env.step_calls),
        episode["steps"],
        episode["stop_reason"],
        current["failed"],
        current["failure_reason"],
        future["start_step"],
    ) == (37, 37, "negative_violation", True, "wrong_place_target", None)
    expected_progress = (first["progress"] + current["progress"]) / 3
    assert (
        episode["progress"],
        current["metrics"]["negative_validation"],
    ) == (
        expected_progress,
        report,
    )
    assert_terminal_recording(recorder, episode, env)
    (event,) = report["violations"]
    (rule,) = event["rules"]
    assert (
        event["episode"],
        event["action_step"],
        event["step_id"],
        event["subtask_index"],
        event["place_pairs"],
        rule["within_xy"],
        rule["gripper_open"],
    ) == (1, 37, "step_2", 2, [[CARROT, PLATE]], True, True)
    assert rule["pick_evidence"]["filtered_contacts"]
    lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[negative_validation]")
    ]
    assert lines == [
        "[negative_validation] episode=1 action_step=37 subtask=2 "
        "result=failed reason=wrong_place_target "
        f"source={CARROT} allowed={PLATE} actual={BASKET} "
        "stop_reason=negative_violation"
    ]


@pytest.mark.parametrize("next_source", [CARROT, BANANA])
def test_evaluator_negative_chunk_drain_preserves_success_snapshot(
    replay, capsys, next_source
):
    frames = [
        (CARROT, None),
        (CARROT, PLATE),
        (BASKET, None),
        (BASKET, None),
        (None, None),
        (BASKET, None),
    ]
    episode, env = replay(
        [CARROT, next_source],
        frames,
        chunk=True,
        overlap=True,
        enable_recording=True,
        instruction_mode="subtask",
    )
    report = episode["metrics"]["negative_validation"]
    first, second = episode["metrics"]["subtasks"]
    assert (
        first["end_step"],
        second["start_step"],
        [
            (event["action_step"], event["suppressed_by"])
            for event in report["diagnostics"]
        ],
        [event["action_step"] for event in report["violations"]],
    ) == (2, 4, [(2, "same_step_success")], [6])
    assert [
        entry["observations"]["step"]
        for entry in env.record_manager.recorded_steps
        if "negative_validation" in entry["step"]["data"]
    ] == [2, 6]
    terminal = env.record_manager.recorded_steps[-1]["step"]["data"]
    assert json.loads(json.dumps(terminal["negative_validation"])) == report
    assert [
        line.split(" result=")[0]
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[negative_validation]")
    ] == [
        "[negative_validation] episode=1 action_step=2 subtask=1",
        "[negative_validation] episode=1 action_step=6 subtask=2",
    ]


@pytest.mark.parametrize("final_receiver", [BASKET, PLATE])
def test_evaluator_drain_replacement_only_scores_fresh_release(
    replay, final_receiver
):
    frames = [
        (None, None),
        (None, None),
        (CARROT, None),
        (CARROT, PLATE),
        (CARROT, None),
        (CARROT, PLATE),
        (None, None),
        (CARROT, None),
        (CARROT, final_receiver),
    ]
    episode, _ = replay(
        [CARROT, CARROT],
        frames,
        receivers=(PLATE, BASKET),
        chunk=True,
        instruction_mode="subtask",
    )
    first, second = episode["metrics"]["subtasks"]
    violations = episode["metrics"]["negative_validation"]["violations"]
    assert (first["end_step"], second["start_step"], episode["success"]) == (
        4,
        7,
        final_receiver == BASKET,
    )
    assert [
        (event["action_step"], event["reason"]) for event in violations
    ] == ([] if final_receiver == BASKET else [(9, "wrong_place_target")])


@pytest.mark.parametrize("receiver", [PLATE, BASKET])
def test_evaluator_negative_toggle_preserves_periodic_positive_log(
    replay, capsys, receiver
):
    frames = [(None, None)] * 49 + [(CARROT, None), (CARROT, receiver)]
    replay([CARROT], frames, negative_validation=False)
    baseline = capsys.readouterr().out.splitlines()
    replay([CARROT], frames, negative_validation=True)
    monitored = capsys.readouterr().out.splitlines()

    expected = [line for line in baseline if "validator_output=" in line]
    assert [line.split(" validator_output=")[0] for line in expected] == [
        "[step=0]",
        "[step=50]",
    ]
    assert [line for line in monitored if "validator_output=" in line] == (
        expected
    )
    assert all(
        "criteria_met_now" in line
        and "stage_scores=" in line
        and "failed=" not in line
        and "negative_validation" not in line
        for line in expected
    )
    (diagnostic,) = [
        line for line in monitored if line.startswith("[negative_validation]")
    ]
    assert (
        "enabled=true triggered=false"
        if receiver == PLATE
        else "action_step=51 subtask=1 result=failed reason=wrong_place_target"
    ) in diagnostic


def test_evaluator_fixed_horizon_pnp_fails_before_first_action(replay, capsys):
    episode, env = replay(
        [None, CARROT],
        [(None, None), (BANANA, None)],
        fixed_horizon_source=CARROT,
    )
    assert (episode["stop_reason"], episode["steps"], env.step_calls) == (
        "episode_error:ValueError",
        0,
        [],
    )
    assert "negative_validation" not in episode["metrics"]
    output = capsys.readouterr().out
    assert "fixed_horizon" in output and "[negative_validation]" not in output


def test_evaluator_monitor_preflight_failure_does_not_start_recording(replay):
    episode, env = replay(
        [CARROT],
        [(CARROT, None), (CARROT, PLATE)],
        fixed_horizon_source=CARROT,
        enable_recording=True,
    )
    assert episode["stop_reason"] == "episode_error:ValueError"
    assert (
        episode["metrics"].get("record_dir"),
        env.record_manager.start_record_calls,
    ) == (None, 0)


@pytest.mark.parametrize("mode", ["full", "subtask"])
@pytest.mark.parametrize("wrong_lift", [False, True], ids=["legal", "wrong"])
def test_evaluator_mixed_middle_pnp_only_monitors_middle_step(
    replay, capsys, mode, wrong_lift
):
    middle = (
        [(BANANA, None)] if wrong_lift else [(CARROT, None), (CARROT, PLATE)]
    )
    frames = [(BASKET, None), *middle, (BANANA, None)]
    episode, env = replay([None, CARROT, None], frames, instruction_mode=mode)
    first, mid, last = episode["metrics"]["subtasks"]
    report = episode["metrics"]["negative_validation"]
    success = not wrong_lift
    assert (
        episode["success"],
        first["success"],
        mid["success"],
        last["start_step"],
        len(env.step_calls),
    ) == (
        success,
        True,
        success,
        4 if success else None,
        4 if success else 1 + len(middle),
    )
    assert [event["reason"] for event in report["violations"]] == (
        ["wrong_object_lifted"] if wrong_lift else []
    )
    assert (
        "negative_validation" in first["metrics"],
        "negative_validation" in last["metrics"],
        capsys.readouterr().out.count("enabled=true triggered=false"),
    ) == (False, False, int(success))


def test_evaluator_standalone_swapped_target_starts_fresh_episode(
    replay, capsys
):
    episodes, _ = replay(
        [CARROT, BANANA],
        [(BANANA, None), (BANANA, BASKET)],
        standalone=True,
        episode_num=2,
        swap={"enabled": True, "swap_per_scene": 2, "selector": "round_robin"},
    )
    events = [
        ep["metrics"]["negative_validation"]["violations"] for ep in episodes
    ]
    assert [
        (
            event["episode"],
            event["action_step"],
            event["reason"],
            event["allowed"],
            event["subtask_index"],
            event["step_id"],
        )
        for (event,) in events
    ] == [
        (1, 1, "wrong_object_lifted", CARROT, None, None),
        (2, 2, "wrong_place_target", PLATE, None, None),
    ]
    assert [
        line.split(" result=")[0]
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[negative_validation]")
    ] == [
        "[negative_validation] episode=1 action_step=1",
        "[negative_validation] episode=2 action_step=2",
    ]


@pytest.mark.parametrize("held", [BANANA, (CARROT, BANANA)])
def test_evaluator_pure_pick_wrong_lift_obeys_same_step_success(replay, held):
    episode, _ = replay(
        [CARROT], [(held, None)], standalone=True, pure_pick=True
    )
    report = episode["metrics"]["negative_validation"]
    simultaneous = isinstance(held, tuple)
    (event,) = report["diagnostics" if simultaneous else "violations"]
    assert (
        episode["success"],
        report["violations"] if simultaneous else episode["stop_reason"],
        event["reason"],
        event["allowed"],
        event["actual"],
        event.get("suppressed_by"),
        event["rules"][0]["rubric"],
        event["place_pairs"],
    ) == (
        simultaneous,
        [] if simultaneous else "negative_violation",
        "wrong_object_lifted",
        CARROT,
        BANANA,
        "same_step_success" if simultaneous else None,
        "pick_rigid",
        [],
    )


def test_evaluator_pure_pick_grasp_without_lift_does_not_trigger_negative(
    replay,
):
    episode, _ = replay(
        [CARROT],
        [(BANANA, None)],
        standalone=True,
        pure_pick=True,
        lift_height=0.02,
    )
    report = episode["metrics"]["negative_validation"]
    assert (episode["success"], report["violations"]) == (False, [])


def test_evaluator_pure_pick_negative_toggle_preserves_positive_metrics(
    replay,
):
    frames = [(None, None), (CARROT, None)]
    without, _ = replay(
        [CARROT],
        frames,
        standalone=True,
        pure_pick=True,
        negative_validation=False,
    )
    with_monitor, _ = replay(
        [CARROT],
        frames,
        standalone=True,
        pure_pick=True,
    )
    report = with_monitor["metrics"].pop("negative_validation")
    assert (with_monitor["success"], with_monitor, report["violations"]) == (
        True,
        without,
        [],
    )
