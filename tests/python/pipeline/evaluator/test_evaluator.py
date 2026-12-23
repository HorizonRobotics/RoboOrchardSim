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

from __future__ import annotations
import math
import sys
import types
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

# Prefer the workspace package over the installed site-packages copy.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pytest
import torch
from robo_orchard_core.envs.env_base import EnvStepReturn
from robo_orchard_core.policy.base import PolicyConfig, PolicyMixin

from robo_orchard_sim.contracts.joint_command import UnifiedJointCommand
from robo_orchard_sim.contracts.policy_binding import (
    CanonicalPolicyInput,
    PolicyBindingSchema,
    PolicyRequirement,
)
from robo_orchard_sim.orchard_env.orchard_env import OrchardEnv
from robo_orchard_sim.orchard_env.task_spec import RoleSpec
from robo_orchard_sim.pipeline.evaluator import (
    EvaluationRuntime,
    Evaluator,
    EvaluatorCfg,
    LaunchConfig,
)
from robo_orchard_sim.pipeline.evaluator.evaluator import SwapConfig
from robo_orchard_sim.task_components.instructions.base import (
    InstructionActor,
    InstructionWrapper,
)
from robo_orchard_sim.task_components.role_registry import TargetRef
from robo_orchard_sim.task_components.validators.base import (
    Validator,
    ValidatorOutput,
)
from robo_orchard_sim.task_components.validators.checkers import (
    SceneCheckerSuite,
)
from robo_orchard_sim.task_components.validators.metrics import (
    MetricStore,
    SceneMetrics,
)
from robo_orchard_sim.task_components.validators.role_scope import RoleScope


@dataclass
class _StepState:
    terminated: bool = False
    truncated: bool = False
    observations: dict[str, int] | None = None


class _StubPolicy(PolicyMixin):
    def __init__(self) -> None:
        self.reset_calls = 0
        self.act_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def act(self, observations: dict[str, Any]) -> dict[str, Any]:
        del observations
        self.act_calls += 1
        return {"joint_action": self.act_calls}


class _ConfiguredStubPolicy(_StubPolicy):
    def __init__(
        self,
        cfg: Any = None,
        observation_space: Any = None,
        action_space: Any = None,
    ) -> None:
        del cfg, observation_space, action_space
        super().__init__()


class _ObservationCapturingPolicy(_StubPolicy):
    def __init__(self) -> None:
        super().__init__()
        self.observations_seen: list[dict[str, Any]] = []

    def act(self, observations: dict[str, Any]) -> dict[str, Any]:
        self.observations_seen.append(dict(observations))
        return super().act(observations)


class _StubPolicyCfg(PolicyConfig[_ConfiguredStubPolicy]):
    class_type: type[_ConfiguredStubPolicy] = _ConfiguredStubPolicy
    factory_calls: int = 0

    def __call__(
        self,
        observation_space: Any = None,
        action_space: Any = None,
    ) -> _ConfiguredStubPolicy:
        self.factory_calls += 1
        return super().__call__(
            observation_space=observation_space,
            action_space=action_space,
        )


class _StubEnvCfg:
    def __init__(
        self,
        env: "_StubStepEnv",
        *,
        record_dir: str | None = None,
    ) -> None:
        self._env = env
        self.record_dir = record_dir

    def __call__(self) -> "_StubStepEnv":
        return self._env


class _StubEnvContextManager:
    created: list["_StubEnvContextManager"] = []

    def __init__(
        self,
        cfg: _StubEnvCfg,
        with_new_stage: bool = False,
        disable_exit_on_stop: bool = True,
    ) -> None:
        self.cfg = cfg
        self.with_new_stage = with_new_stage
        self.disable_exit_on_stop = disable_exit_on_stop
        self.enter_calls = 0
        self.exit_calls = 0
        self.env = cfg()
        self.created.append(self)

    def __enter__(self) -> "_StubStepEnv":
        self.enter_calls += 1
        if self.cfg.record_dir is not None:
            self.env.record_manager = _StubRecordManager(
                file_path=self.cfg.record_dir
            )
        return self.env

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        del exc_type, exc_val, exc_tb
        self.exit_calls += 1


class _StubLauncher:
    created: list["_StubLauncher"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = dict(kwargs)
        self.app = object()
        self.close_calls = 0
        self.created.append(self)

    def close(self) -> None:
        self.close_calls += 1


class _StubStepEnv:
    def __init__(
        self,
        episodes: list[list[_StepState]],
        *,
        num_envs: int = 1,
    ) -> None:
        self._episodes = episodes
        self._episode_index = 0
        self._active_steps: list[_StepState] = []
        self.scene = _StubScene(
            {
                "actor_a": _StubAsset(
                    root_state_w=self._root_state(
                        num_envs=num_envs,
                        pos=self._positions_per_env(
                            num_envs=num_envs,
                            base_pos=(0.0, 0.1, 0.2),
                        ),
                    ),
                    category="apple",
                    actor_type="fruit",
                    uuid="uuid-apple",
                ),
                "actor_b": _StubAsset(
                    root_state_w=self._root_state(
                        num_envs=num_envs,
                        pos=self._positions_per_env(
                            num_envs=num_envs,
                            base_pos=(1.0, 1.1, 1.2),
                        ),
                    ),
                    category="basket",
                    actor_type="container",
                    uuid="uuid-basket",
                ),
            }
        )
        self.current_step = 0
        self.step_dt = 0.04
        self.num_envs = num_envs
        self.reset_calls: list[dict[str, Any]] = []
        self.step_calls: list[dict[str, Any]] = []
        self.record_manager = None

    @property
    def step_count(self) -> int:
        return self.current_step

    def _positions_per_env(
        self,
        *,
        num_envs: int,
        base_pos: tuple[float, float, float],
    ) -> tuple[float, float, float] | list[tuple[float, float, float]]:
        if num_envs == 1:
            return base_pos
        return [
            tuple(coord + env_idx for coord in base_pos)
            for env_idx in range(num_envs)
        ]

    def _root_state(
        self,
        *,
        num_envs: int,
        pos: tuple[float, float, float] | list[tuple[float, float, float]],
    ) -> torch.Tensor:
        state = torch.zeros((num_envs, 13), dtype=torch.float64)
        if isinstance(pos, list):
            state[:, :3] = torch.tensor(pos, dtype=torch.float64)
        else:
            state[:, :3] = torch.tensor(pos, dtype=torch.float64)
        state[:, 3] = 1.0
        return state

    def _set_actor_pose(
        self,
        name: str,
        pos: tuple[float, float, float] | list[tuple[float, float, float]],
    ) -> None:
        self.scene[name].data = _StubAssetData(
            root_state_w=self._root_state(num_envs=self.num_envs, pos=pos)
        )

    def reset(self, **kwargs: Any) -> EnvStepReturn:
        self.reset_calls.append(dict(kwargs))
        self.current_step = 0
        self._active_steps = list(self._episodes[self._episode_index])
        self._episode_index += 1
        return EnvStepReturn(
            observations={"step": 0},
            rewards=None,
            terminated=None,
            truncated=None,
            info={"seed": kwargs.get("seed")},
        )

    def step(
        self, action: dict[str, Any] | None = None, *, record: bool = True
    ) -> EnvStepReturn:
        if action is None:
            return EnvStepReturn(
                observations={"step": self.current_step},
                rewards=None,
                terminated=False,
                truncated=False,
                info={"step": self.current_step},
            )
        self.step_calls.append(action)
        if not self._active_steps:
            raise RuntimeError("No step states configured for this episode.")

        step_state = self._active_steps.pop(0)
        self.current_step += 1
        self._set_actor_pose(
            "actor_a",
            self._positions_per_env(
                num_envs=self.num_envs,
                base_pos=(0.3, 0.4, 0.5),
            ),
        )
        self._set_actor_pose(
            "actor_b",
            self._positions_per_env(
                num_envs=self.num_envs,
                base_pos=(1.3, 1.4, 1.5),
            ),
        )
        observations = step_state.observations or {"step": self.current_step}
        if record and self.record_manager is not None:
            self.record_manager.record_step(observations)
        return EnvStepReturn(
            observations=observations,
            rewards=None,
            terminated=step_state.terminated,
            truncated=step_state.truncated,
            info={"step": self.current_step},
        )

    def close(self) -> None:
        return None


class _StubAssetData:
    def __init__(self, root_state_w: torch.Tensor) -> None:
        self.root_state_w = root_state_w
        self.root_pos_w = root_state_w[:, :3]
        self.root_quat_w = root_state_w[:, 3:7]
        self.root_lin_vel_w = root_state_w[:, 7:10]
        self.root_ang_vel_w = root_state_w[:, 10:13]


class _StubAsset:
    def __init__(
        self,
        root_state_w: torch.Tensor,
        *,
        category: str = "unknown",
        actor_type: str = "unknown",
        uuid: str = "unknown",
    ) -> None:
        self.data = _StubAssetData(root_state_w=root_state_w)
        self.cfg = SimpleNamespace(
            category=category,
            actor_type=actor_type,
            uuid=uuid,
        )


class _StubScene:
    def __init__(self, assets: dict[str, _StubAsset]) -> None:
        self._assets = assets

    def keys(self) -> list[str]:
        return list(self._assets.keys())

    def __getitem__(self, key: str) -> _StubAsset:
        return self._assets[key]


class _StubSettlingEnv(_StubStepEnv):
    def __init__(
        self,
        episodes: list[list[_StepState]],
        settle_states: list[dict[str, torch.Tensor]],
    ) -> None:
        super().__init__(episodes=episodes)
        self._settle_states = settle_states
        self._settle_index = 0
        self.scene = _StubScene(
            {
                name: _StubAsset(root_state_w=state.clone())
                for name, state in settle_states[0].items()
            }
        )
        self.scene._assets["actor_a"] = _StubAsset(
            root_state_w=self._root_state(num_envs=1, pos=(0.0, 0.1, 0.2)),
            category="apple",
            actor_type="fruit",
            uuid="uuid-apple",
        )
        self.scene._assets["actor_b"] = _StubAsset(
            root_state_w=self._root_state(num_envs=1, pos=(1.0, 1.1, 1.2)),
            category="basket",
            actor_type="container",
            uuid="uuid-basket",
        )

    def step(
        self, action: dict[str, Any] | None = None, *, record: bool = True
    ) -> EnvStepReturn:
        if action is None:
            state = self._settle_states[
                min(self._settle_index, len(self._settle_states) - 1)
            ]
            for name, root_state_w in state.items():
                self.scene[name].data.root_state_w = root_state_w.clone()
            self._settle_index += 1
            return EnvStepReturn(
                observations={"settle_step": self._settle_index},
                rewards=None,
                terminated=False,
                truncated=False,
                info={"settle_step": self._settle_index},
            )

        return super().step(action, record=record)


class _StubValidator:
    metric_store = None
    fixed_horizon = False

    def __init__(
        self,
        success_step: int,
    ) -> None:
        self.success_step = success_step
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def evaluate(self, env: _StubStepEnv, env_idx: int = 0) -> ValidatorOutput:
        del env_idx
        success = env.current_step >= self.success_step
        progress = min(env.current_step / max(self.success_step, 1), 1.0)
        return ValidatorOutput(
            success=success,
            progress=progress,
            metrics={"current_step": env.current_step},
        )


class _StubCounterfactualValidator:
    metric_store = None
    fixed_horizon = True

    def __init__(self) -> None:
        self.reset_calls = 0
        self.finalize_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def evaluate(self, env: _StubStepEnv, env_idx: int = 0) -> ValidatorOutput:
        del env_idx
        return ValidatorOutput(
            success=False,
            progress=0.0,
            metrics={"current_step": env.current_step},
        )

    def finalize(self) -> ValidatorOutput:
        self.finalize_calls += 1
        return ValidatorOutput(
            success=True,
            progress=1.0,
            metrics={"counterfactual": {"finalized": True}},
        )


@dataclass
class _StubInstruction:
    actor_description_mode: str = "seen"
    render_calls: list[dict[str, Any]] = field(default_factory=list)

    def render(
        self,
        actors: dict[str, Any] | None = None,
        template_seed: int | None = None,
        actor_description_seed: int | None = None,
    ) -> str:
        self.render_calls.append(
            {
                "actors": actors,
                "template_seed": template_seed,
                "actor_description_seed": actor_description_seed,
            }
        )
        return (
            "instruction-template-"
            f"{template_seed}-actor-{actor_description_seed}"
        )


@dataclass
class _StubInstructionActor:
    name: str


@dataclass
class _StubTask:
    success_steps: list[int]
    instruction: Any = None
    _validator_index: int = 0
    validator_contexts: list[Any] = field(default_factory=list)
    pick_object: Any = field(
        default_factory=lambda: SimpleNamespace(scene_name="actor_a")
    )
    place_object: Any = field(
        default_factory=lambda: SimpleNamespace(scene_name="actor_b")
    )

    roles: ClassVar[dict[str, Any]] = {
        "pick": RoleSpec(description="the object to pick up"),
        "place": RoleSpec(description="where it goes"),
    }

    def get_role_candidates(
        self, role_id: str, *, swap: bool = False
    ) -> list[TargetRef]:
        spec = getattr(self, f"{role_id}_object")
        return [TargetRef(spec.scene_name)]

    def get_operable_scene_names(self) -> list[str]:
        return ["actor_a", "actor_b"]

    def build_validator(
        self,
        context: Any = None,
    ) -> _StubValidator:
        success_step = self.success_steps[self._validator_index]
        self._validator_index += 1
        self.validator_contexts.append(context)
        return _StubValidator(success_step=success_step)

    def build_instruction_context(
        self,
        env: Any,
        *,
        actor_description_seed: int,
        context: Any = None,
    ) -> dict[str, Any]:
        del context
        return {
            "actor1": InstructionActor.from_rigid_object(
                env.scene[self.pick_object.scene_name],
                actor_description_mode=self.instruction.actor_description_mode,
                actor_description_seed=actor_description_seed,
            ),
            "actor2": InstructionActor.from_rigid_object(
                env.scene[self.place_object.scene_name],
                actor_description_mode=self.instruction.actor_description_mode,
                actor_description_seed=actor_description_seed,
            ),
        }


class _QueueInstruction:
    def render(self, *, actors, template_seed, actor_description_seed):
        return actors["text"]


class _QueueChecker:
    def evaluate(self, env, context, scope, env_idx=0):
        return SceneMetrics(
            global_values={f"observed_step_{env.current_step}": True}
        )

    def reset(self):
        pass


class _QueueTask(_StubTask):
    def __init__(self, *, fixed_horizon=False, support_queue=True):
        super().__init__(success_steps=[1, 4])
        self.instruction = _QueueInstruction()
        self.pick_object = SimpleNamespace(scene_name="actor_b")
        self.place_object = SimpleNamespace(scene_name="actor_a")
        self.fixed_horizon = fixed_horizon
        self.support_queue = support_queue

    def build_subtask_queue(self, seed, num_rounds):
        if not self.support_queue:
            raise NotImplementedError("_QueueTask has no subtask queue")
        bindings = [
            {"pick": TargetRef("actor_a"), "place": TargetRef("actor_b")},
            {"pick": TargetRef("actor_b"), "place": TargetRef("actor_a")},
        ]
        return [dict(bindings[index % 2]) for index in range(num_rounds)]

    def build_instruction_context(
        self, env, *, actor_description_seed, context=None
    ):
        bindings = context.role_registry.bindings(0)
        pick = bindings["pick"].scene_name
        place = bindings["place"].scene_name
        return {"text": f"{pick} to {place} at step {env.current_step}"}

    def build_validator(self, context=None):
        self.validator_contexts.append(context)
        pick = context.role_registry.resolve_one("pick").scene_name
        success_step = self.success_steps[0 if pick == "actor_a" else 1]

        def placed(env):
            return env.current_step >= success_step

        store = MetricStore(RoleScope.from_entities(("actor_a", "actor_b")))
        validator = Validator(
            criteria=[placed],
            criteria_name=["placed"],
            context=context,
            checker_suite=SceneCheckerSuite((_QueueChecker(),)),
            metric_store=store,
        )
        validator.fixed_horizon = self.fixed_horizon
        return validator


class _ProgressQueueTask(_QueueTask):
    evaluation_criteria_names = ("reached", "placed", "complete")

    def __init__(self, *, outcomes):
        super().__init__()
        self.outcomes = outcomes

    def build_validator(self, context=None):
        success, progress = self.outcomes[len(self.validator_contexts)]
        self.validator_contexts.append(context)
        store = MetricStore(RoleScope.from_entities(("actor_a", "actor_b")))
        return Validator(
            criteria=[
                lambda env: progress >= 0.5,
                lambda env: progress >= 1.0,
                lambda env: success,
            ],
            criteria_name=list(self.evaluation_criteria_names),
            success_criteria=[2],
            progress_criteria=[0, 1],
            context=context,
            checker_suite=SceneCheckerSuite((_QueueChecker(),)),
            metric_store=store,
        )


class _TimelineQueueTask(_QueueTask):
    def build_validator(self, context=None):
        self.validator_contexts.append(context)
        success_step = 3 * len(self.validator_contexts) - 2
        return Validator(
            criteria=[lambda env: env.current_step == success_step],
            criteria_name=["placed"],
        )


class _TransientPlacementQueueTask(_QueueTask):
    def build_validator(self, context=None):
        pick = context.role_registry.resolve_one("pick").scene_name
        target_height = 1 if pick == "actor_a" else 4
        store = MetricStore(RoleScope.from_entities(("actor_a", "actor_b")))
        return Validator(
            criteria=[
                lambda env: bool(
                    env.scene["actor_a"].data.root_pos_w[0, 2] == target_height
                )
            ],
            criteria_name=["placed"],
            context=context,
            metric_store=store,
            checker_suite=SceneCheckerSuite((_QueueChecker(),)),
        )


class _RelativeHeightQueueTask(_QueueTask):
    def build_validator(self, context=None):
        pick = context.role_registry.resolve_one("pick").scene_name
        required_delta = 0.5 if pick == "actor_a" else 1.5

        def lifted(env):
            initial_height = context.init_state_of("actor_a")[2]
            height = env.scene["actor_a"].data.root_pos_w[0, 2]
            return bool(height - initial_height >= required_delta)

        return Validator(criteria=[lifted], criteria_name=["lifted"])


class _MovingQueueEnv(_StubStepEnv):
    def step(self, action=None):
        step_return = super().step(action)
        if action is not None:
            self.scene["actor_a"].data.root_state_w[:, 2] = self.current_step
        return step_return


class _QueueSingleStepPolicy(_StubPolicy):
    def act(self, observations):
        return {"instruction": observations.instruction, "offset": 0}


class _QueueChunkPolicy(_StubPolicy):
    def __init__(self):
        super().__init__()
        self.pending = []

    def reset(self):
        self.pending = []

    def act(self, observations):
        if not self.pending:
            self.pending = [
                {"instruction": observations.instruction, "offset": offset}
                for offset in range(3)
            ]
        return self.pending.pop(0)

    def has_pending_actions(self):
        return bool(self.pending)


class _StatefulQueueChunkPolicy(_QueueChunkPolicy):
    def __init__(self):
        super().__init__()
        self.session = 0

    def reset(self):
        super().reset()
        self.session += 1

    def act(self, observations):
        return {**super().act(observations), "session": self.session}


class _ClearableQueueChunkPolicy(_StatefulQueueChunkPolicy):
    def clear_pending_actions(self):
        self.pending = []


class _InstructionCapturingQueueChunkPolicy(_ClearableQueueChunkPolicy):
    def act(self, observations):
        return {
            **super().act(observations),
            "received_instruction": observations.instruction,
        }


@dataclass
class _StubManipulatorProfile:
    ee_body_name: str
    gripper_joint_names: tuple[str, ...] = ()
    gripper_body_names: tuple[str, ...] = ()


@dataclass
class _StubRobotInfo:
    manipulator_profile: _StubManipulatorProfile
    gripper_open_val: list[float]
    gripper_close_val: list[float]
    t_standard_tcp_to_robot_ee: list[list[float]] = field(
        default_factory=lambda: torch.eye(4).tolist()
    )


class _StubEmbodiment:
    scene_name = "robots/dualarm_piperx"

    def get_robot_info_cfgs(self) -> dict[str, _StubRobotInfo]:
        return {
            "left_arm": _StubRobotInfo(
                manipulator_profile=_StubManipulatorProfile(
                    ee_body_name="left_link6",
                    gripper_joint_names=("left_joint7", "left_joint8"),
                ),
                gripper_open_val=[0.05, -0.05],
                gripper_close_val=[0.0, 0.0],
            ),
            "right_arm": _StubRobotInfo(
                manipulator_profile=_StubManipulatorProfile(
                    ee_body_name="right_link6",
                    gripper_joint_names=("right_joint7", "right_joint8"),
                ),
                gripper_open_val=[0.05, -0.05],
                gripper_close_val=[0.0, 0.0],
            ),
        }

    def get_policy_binding_schema(self) -> PolicyBindingSchema:
        return PolicyBindingSchema(
            schema_version="1",
            embodiment_type="stub",
        )

    def translate_joint_command_to_env_action(
        self,
        action: UnifiedJointCommand,
    ) -> dict[str, Any]:
        return {
            "translated_joint_action": action.values.clone(),
            "joint_names": action.joint_names,
        }


@dataclass
class _StubOrchardEnv(OrchardEnv):
    env: _StubStepEnv
    success_steps: list[int]
    embodiment: Any = field(default_factory=_StubEmbodiment)
    task: _StubTask = field(init=False)
    record_dir: str | None = None

    def __post_init__(self) -> None:
        self.task = _StubTask(success_steps=self.success_steps)

    def configure_recording(
        self,
        file_path: str | None = None,
        controller: object | None = None,
    ) -> "_StubOrchardEnv":
        del controller
        self.record_dir = file_path
        return self

    def to_isaac_env_cfg(self) -> _StubEnvCfg:
        return _StubEnvCfg(self.env, record_dir=self.record_dir)


class _StubTaskRegistry:
    def __init__(self, tasks: list[_StubOrchardEnv]) -> None:
        self._tasks = list(tasks)
        self.build_calls: list[str] = []
        self.build_kwargs: list[dict[str, object | None]] = []

    def build_task(
        self,
        task_name: str,
        *,
        resolver: object | None = None,
        config_path: str | None = None,
    ) -> _StubOrchardEnv:
        self.build_calls.append(task_name)
        self.build_kwargs.append(
            {
                "resolver": resolver,
                "config_path": config_path,
            }
        )
        if not self._tasks:
            raise RuntimeError("No stub tasks left to build.")
        return self._tasks.pop(0)


class _StubRecordManager:
    def __init__(self, file_path: str | None = None) -> None:
        self.file_path = file_path
        self._pending_episode_data: dict[str, Any] | None = None
        self.recorded_episodes: list[dict[str, Any]] = []
        self.start_record_calls = 0
        self._recording_active = False
        self.step_user_data: dict[str, Any] = {}
        self.recorded_steps: list[dict[str, Any]] = []

    def update_step_user_data(self, data: dict[str, Any]) -> None:
        self.step_user_data.update(deepcopy(data))

    def record_step(
        self,
        observations: dict[str, Any],
        *,
        step_count: int | None = None,
        final: bool = False,
    ) -> bool:
        del step_count, final
        self.recorded_steps.append(
            {
                "observations": deepcopy(observations),
                "step": deepcopy(self.step_user_data),
            }
        )
        self.step_user_data.clear()
        return True

    def set_episode_user_data(self, data: dict[str, Any]) -> None:
        self._pending_episode_data = deepcopy(data)

    def record_pre_reset(self) -> None:
        if self._pending_episode_data is not None:
            self.recorded_episodes.append(self._pending_episode_data)
            self._pending_episode_data = None
        self._recording_active = False

    def start_record(self, *, prefix: str = "") -> bool:
        del prefix
        self.start_record_calls += 1
        if self._recording_active:
            return False
        self._recording_active = True
        return True


def test_evaluate_rgb_only_with_depth_policy_raises_configuration_error(
    tmp_path,
):
    class DepthPolicy(_StubPolicy):
        def policy_requirement(self):
            return PolicyRequirement(required_camera_modalities=("depth",))

    evaluator = EvaluatorCfg(
        task_name="place_a2b", asset_root=str(tmp_path), camera_mode="rgb_only"
    )()
    with pytest.raises(ValueError, match="camera_mode=rgb_only.*depth"):
        evaluator.evaluate(DepthPolicy())


class TestEvaluator:
    def build_composite_runtime(self, monkeypatch, tmp_path, *, outcomes):
        import yaml

        from robo_orchard_sim.orchard_env.task_templates import (
            composite_params,
            composite_task,
        )

        env = _StubStepEnv(episodes=[[_StepState() for _ in range(10)]])
        nodes = []
        steps = []
        for index, outcome in enumerate(outcomes):
            bindings = {
                "pick": TargetRef("actor_a"),
                "place": TargetRef("actor_b"),
            }
            instruction = f"compiled instruction {index}"
            nodes.append(
                {
                    "id": str(index),
                    "task_type": "place_a2b",
                    "instruction": instruction,
                    "role_bindings": bindings,
                }
            )
            steps.append(
                composite_task.CompositeStep(
                    id=str(index),
                    task_type="place_a2b",
                    instruction=instruction,
                    task=_ProgressQueueTask(outcomes=[outcome]),
                    role_bindings=bindings,
                )
            )
        params = composite_params.CompositeTaskParams(
            full_instruction="complete original instruction",
            subtask_queue=nodes,
        )
        orchard = _StubOrchardEnv(env=env, success_steps=[])
        orchard.task = composite_task.CompositeTask(
            params=params, steps=tuple(steps)
        )
        self.patch_runtime(monkeypatch, tasks=[orchard])
        path = tmp_path / "composite.yaml"
        path.write_text(
            yaml.safe_dump(
                {"task": {"params": params.model_dump(mode="json")}}
            )
        )
        return env, path

    @pytest.mark.parametrize(
        "mode,expected_sessions", [("full", [1, 1]), ("subtask", [1, 2])]
    )
    def test_composite_evaluator_timeout_clears_chunk_and_preserves_mode(
        self, monkeypatch, tmp_path, mode, expected_sessions
    ):
        env, path = self.build_composite_runtime(
            monkeypatch,
            tmp_path,
            outcomes=[(False, 0.5), (True, 1.0)],
        )
        result = EvaluatorCfg(
            task_name="composite",
            task_config_path=str(path),
            asset_root="/assets",
            max_steps=8,
            subtask_max_steps=[1, 2],
            instruction_mode=mode,
        )().evaluate(_ClearableQueueChunkPolicy())
        expected_texts = (
            ["complete original instruction"] * 2
            if mode == "full"
            else [
                "compiled instruction 0",
                "compiled instruction 1",
            ]
        )
        assert [
            (action["instruction"], action["offset"], action["session"])
            for action in env.step_calls
        ] == list(zip(expected_texts, [0, 0], expected_sessions, strict=True))
        episode = result.episode_results[0]
        assert (
            episode.progress,
            episode.metrics["task_progress_ordered"],
            len(env.reset_calls),
        ) == (0.75, 0.25, 1)

    @pytest.mark.parametrize(
        ("mode", "max_steps", "expected"),
        [
            ("full", 2, "complete original instruction"),
            (
                "subtask",
                2,
                "subtask_1: compiled instruction 0\n"
                "subtask_2: compiled instruction 1",
            ),
            ("subtask", 1, "subtask_1: compiled instruction 0"),
        ],
    )
    def test_composite_replay_instruction_records_only_executed_subtasks(
        self, monkeypatch, tmp_path, mode, max_steps, expected
    ):
        monkeypatch.setitem(
            sys.modules,
            "robo_orchard_sim.ext.envs.managers.record",
            types.SimpleNamespace(
                ManualRecordControllerCfg=types.SimpleNamespace
            ),
        )
        env, path = self.build_composite_runtime(
            monkeypatch, tmp_path, outcomes=[(True, 1.0)] * 2
        )
        env.record_manager = _StubRecordManager()
        result = EvaluatorCfg(
            task_name="composite",
            task_config_path=str(path),
            asset_root="/assets",
            record_dir=str(tmp_path / "records"),
            enable_recording=True,
            max_steps=max_steps,
            instruction_mode=mode,
        )().evaluate(_QueueSingleStepPolicy())
        assert result.episode_results[0].instruction == expected
        assert (
            env.record_manager.recorded_episodes[0]["meta_dict"]["instruction"]
            == expected
        )

    def test_composite_evaluator_four_steps_preserves_existing_aggregation(
        self, monkeypatch, tmp_path
    ):
        env, path = self.build_composite_runtime(
            monkeypatch,
            tmp_path,
            outcomes=[(True, 1.0), (False, 0.5), (True, 1.0), (False, 0.0)],
        )
        result = EvaluatorCfg(
            task_name="composite",
            task_config_path=str(path),
            asset_root="/assets",
            max_steps=8,
            subtask_max_steps=[1] * 4,
        )().evaluate(_QueueSingleStepPolicy())
        episode = result.episode_results[0]
        assert (
            episode.progress,
            episode.metrics["task_progress_ordered"],
            len(env.reset_calls),
        ) == (0.625, 0.375, 1)

    @pytest.mark.parametrize(
        "budgets",
        [None, [1, 2]],
        ids=["success-in-chunk", "success-at-local-limit"],
    )
    def test_composite_evaluator_full_success_preserves_cached_actions(
        self, monkeypatch, tmp_path, budgets
    ):
        env, path = self.build_composite_runtime(
            monkeypatch,
            tmp_path,
            outcomes=[(True, 1.0), (True, 1.0)],
        )
        result = EvaluatorCfg(
            task_name="composite",
            task_config_path=str(path),
            asset_root="/assets",
            max_steps=8,
            instruction_mode="full",
            subtask_max_steps=budgets,
        )().evaluate(_InstructionCapturingQueueChunkPolicy())
        assert (
            result.episode_results[0].success,
            env.step_calls,
        ) == (
            True,
            [
                {
                    "instruction": "complete original instruction",
                    "offset": index,
                    "session": 1,
                    "received_instruction": "complete original instruction",
                }
                for index in range(2)
            ],
        )

    def test_composite_evaluator_full_success_freezes_aligned_stage_records(
        self, monkeypatch, tmp_path
    ):
        _, path = self.build_composite_runtime(
            monkeypatch,
            tmp_path,
            outcomes=[(True, 1.0)] * 3,
        )
        episode = (
            EvaluatorCfg(
                task_name="composite",
                task_config_path=str(path),
                asset_root="/assets",
                max_steps=10,
                instruction_mode="full",
            )()
            .evaluate(_StatefulQueueChunkPolicy())
            .episode_results[0]
        )
        assert [
            (
                record["start_step"],
                record["end_step"],
                record["checker_summary"]["global"],
            )
            for record in episode.metrics["subtasks"]
        ] == [
            (step, step, {f"observed_step_{step}": True})
            for step in range(1, 4)
        ]

    def test_composite_evaluator_full_unsafe_chunk_policy_fails_before_reset(
        self, monkeypatch, tmp_path
    ):
        env, path = self.build_composite_runtime(
            monkeypatch,
            tmp_path,
            outcomes=[(False, 0.0), (True, 1.0)],
        )
        with EvaluatorCfg(
            task_name="composite",
            task_config_path=str(path),
            asset_root="/assets",
            subtask_max_steps=[1, 1],
            instruction_mode="full",
        )() as evaluator:
            with pytest.raises(ValueError, match="clear_pending_actions"):
                evaluator.evaluate(_StatefulQueueChunkPolicy())
        assert env.reset_calls == []

    def test_composite_evaluator_global_timeout_keeps_future_scores_empty(
        self, monkeypatch, tmp_path
    ):
        _, path = self.build_composite_runtime(
            monkeypatch,
            tmp_path,
            outcomes=[(False, 0.5), (True, 1.0)],
        )
        result = EvaluatorCfg(
            task_name="composite",
            task_config_path=str(path),
            asset_root="/assets",
            max_steps=1,
        )().evaluate(_QueueSingleStepPolicy())
        future = result.episode_results[0].metrics["subtasks"][1]
        assert (
            future["start_step"],
            future["instruction"],
            future["success"],
            future["progress"],
            future["metrics"]["criteria_reached"],
            future["stage_scores"],
        ) == (None, None, False, 0.0, {}, {})

    @pytest.mark.parametrize(
        ("first_success", "first_budget", "first_end"),
        [(1, None, 3), (1, 1, 1), (1, 2, 2), (100, 1, 1), (100, 2, 2)],
        ids=[
            "drain",
            "success-cut-1",
            "success-cut-2",
            "timeout-1",
            "timeout-2",
        ],
    )
    def test_step_data_recording_round_switch_keeps_action_frame_alignment(
        self, monkeypatch, first_success, first_budget, first_end
    ):
        env, task = self.build_queue_runtime(monkeypatch)
        task.success_steps = [first_success, 4]
        record_module = types.ModuleType(
            "robo_orchard_sim.ext.envs.managers.record"
        )
        record_module.ManualRecordControllerCfg = SimpleNamespace
        monkeypatch.setitem(sys.modules, record_module.__name__, record_module)

        EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=2,
            max_steps=6,
            subtask_max_steps=[first_budget, None],
            enable_recording=True,
        )().evaluate(_QueueChunkPolicy())

        expected = [
            *["actor_a to actor_b at step 0"] * first_end,
            *[f"actor_b to actor_a at step {first_end}"] * (4 - first_end),
        ]
        assert env.record_manager.recorded_steps == [
            {
                "observations": {"step": step},
                "step": {
                    "data": {
                        "instruction": instruction,
                        "task_progress": (
                            0.5 * (first_success <= min(step, first_end))
                            + 0.5 * (step == 4)
                        ),
                    }
                },
            }
            for step, instruction in enumerate(expected, start=1)
        ]
        assert [action["instruction"] for action in env.step_calls] == expected

    @pytest.mark.parametrize("has_instruction", [True, False])
    def test_step_data_recording_single_round_writes_text_or_empty_string(
        self, monkeypatch, has_instruction
    ):
        env, task = self.build_queue_runtime(monkeypatch)
        task.success_steps = [2, 4]
        if not has_instruction:
            task.instruction = None
        record_module = types.ModuleType(
            "robo_orchard_sim.ext.envs.managers.record"
        )
        record_module.ManualRecordControllerCfg = SimpleNamespace
        monkeypatch.setitem(sys.modules, record_module.__name__, record_module)

        EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            max_steps=6,
            enable_recording=True,
        )().evaluate(_QueueSingleStepPolicy())

        expected = "actor_b to actor_a at step 0" if has_instruction else ""
        assert env.record_manager.recorded_steps == [
            {
                "observations": {"step": step},
                "step": {
                    "data": {
                        "instruction": expected,
                        "task_progress": float(step == 4),
                    }
                },
            }
            for step in range(1, 5)
        ]

    @pytest.mark.parametrize(
        ("enable_recording", "num_record"), [(False, None), (True, 0)]
    )
    def test_step_data_recording_disabled_or_quota_exhausted_omits_step_data(
        self, monkeypatch, enable_recording, num_record
    ):
        env, _ = self.build_queue_runtime(monkeypatch)
        env.record_manager = _StubRecordManager()

        EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            max_steps=1,
            enable_recording=enable_recording,
            num_record=num_record,
        )().evaluate(_QueueSingleStepPolicy())

        assert env.record_manager.recorded_steps == [
            {"observations": {"step": 1}, "step": {}}
        ]

    @pytest.mark.parametrize("max_steps", [3, 4], ids=["timeout", "success"])
    def test_step_data_recording_single_task_matches_post_action_progress(
        self, monkeypatch, max_steps
    ):
        env = _StubStepEnv(episodes=[[_StepState() for _ in range(4)]])
        orchard = _StubOrchardEnv(env=env, success_steps=[4])
        self.patch_runtime(monkeypatch, tasks=[orchard])
        record_module = types.ModuleType(
            "robo_orchard_sim.ext.envs.managers.record"
        )
        record_module.ManualRecordControllerCfg = SimpleNamespace
        monkeypatch.setitem(sys.modules, record_module.__name__, record_module)

        EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            max_steps=max_steps,
            enable_recording=True,
        )().evaluate(_StubPolicy())

        metadata = env.record_manager.recorded_episodes[0]["meta_dict"]
        recorded_progress = [
            frame["step"]["data"]["task_progress"]
            for frame in env.record_manager.recorded_steps
        ]
        assert (recorded_progress, metadata["task_progress"]) == (
            [step / 4 for step in range(1, max_steps + 1)],
            recorded_progress[-1],
        )

    def test_evaluate_terminal_recording_drop_preserves_score(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = _StubStepEnv(episodes=[[_StepState()]])
        orchard = _StubOrchardEnv(env=env, success_steps=[1])
        self.patch_runtime(monkeypatch, tasks=[orchard])
        record_module = types.ModuleType(
            "robo_orchard_sim.ext.envs.managers.record"
        )
        record_module.ManualRecordControllerCfg = SimpleNamespace
        monkeypatch.setitem(sys.modules, record_module.__name__, record_module)

        def drop_frame(manager, observations, *, step_count, final):
            del manager, observations, step_count
            return not final

        monkeypatch.setattr(_StubRecordManager, "record_step", drop_frame)
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            max_steps=1,
            enable_recording=True,
        )().evaluate(_StubPolicy())

        episode = result.episode_results[0]
        metadata = env.record_manager.recorded_episodes[0]["meta_dict"]
        assert (
            episode.success,
            episode.steps,
            episode.progress,
            episode.stop_reason,
            episode.metrics.get("recording_error"),
            metadata["task_progress"],
        ) == (True, 1, 1.0, "success", "terminal_frame_dropped", 1.0)

    @pytest.mark.parametrize("mode", ["full", "subtask"])
    @pytest.mark.parametrize(
        ("outcomes", "budgets", "expected"),
        [
            (
                [(True, 1.0), (False, 0.5), (True, 1.0)],
                [1, 2, 1],
                [1.0 / 3.0, 0.5, 0.5, 2.5 / 3.0],
            ),
            (
                [(False, 0.5), (True, 1.0), (False, 0.0)],
                [2, 1, 1],
                [0.5 / 3.0, 0.5 / 3.0, 0.5, 0.5],
            ),
            (
                [(True, 0.5), (False, 0.5)],
                [1, 2],
                [0.5, 0.75, 0.75],
            ),
        ],
        ids=["partial-timeout", "failed-prefix", "success-normalized"],
    )
    def test_step_data_recording_composite_rounds_records_overall_progress(
        self, monkeypatch, tmp_path, mode, outcomes, budgets, expected
    ):
        env, path = self.build_composite_runtime(
            monkeypatch, tmp_path, outcomes=outcomes
        )
        record_module = types.ModuleType(
            "robo_orchard_sim.ext.envs.managers.record"
        )
        record_module.ManualRecordControllerCfg = SimpleNamespace
        monkeypatch.setitem(sys.modules, record_module.__name__, record_module)

        EvaluatorCfg(
            task_name="composite",
            task_config_path=str(path),
            asset_root="/assets",
            max_steps=8,
            subtask_max_steps=budgets,
            instruction_mode=mode,
            enable_recording=True,
        )().evaluate(_QueueSingleStepPolicy())

        metadata = env.record_manager.recorded_episodes[0]["meta_dict"]
        recorded_progress = [
            frame["step"]["data"]["task_progress"]
            for frame in env.record_manager.recorded_steps
        ]
        assert recorded_progress == pytest.approx(expected)
        assert recorded_progress[-1] == metadata["task_progress"]

    def patch_runtime(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        tasks: list[_StubOrchardEnv],
    ) -> _StubTaskRegistry:
        from robo_orchard_sim.pipeline.evaluator import (
            evaluator as evaluator_module,
        )

        _StubEnvContextManager.created.clear()
        _StubLauncher.created.clear()
        registry = _StubTaskRegistry(tasks=tasks)
        monkeypatch.setattr(
            evaluator_module,
            "_get_isaac_env_context_manager_cls",
            lambda: _StubEnvContextManager,
        )
        monkeypatch.setattr(
            evaluator_module,
            "_create_launcher",
            lambda **kwargs: _StubLauncher(**kwargs),
        )
        monkeypatch.setattr(
            evaluator_module,
            "_close_launcher",
            lambda launcher: launcher.close(),
        )
        monkeypatch.setattr(
            evaluator_module,
            "_create_asset_registry",
            lambda asset_root: f"registry:{asset_root}",
        )
        monkeypatch.setattr(
            evaluator_module,
            "_create_asset_resolver",
            lambda *, registry_obj, seed, active_snapshot=None, splits=None: (
                types.SimpleNamespace(
                    registry=registry_obj,
                    splits=splits,
                    rng=f"rng:{seed}",
                    active_snapshot=active_snapshot,
                )
            ),
        )
        monkeypatch.setattr(
            evaluator_module,
            "_get_task_builder",
            lambda: registry.build_task,
        )
        return registry

    def build_evaluator(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        episodes: list[list[_StepState]],
        success_steps: list[int],
        episode_num: int,
        max_steps: int,
        seed: int = 0,
    ) -> tuple[Any, _StubStepEnv, _StubTaskRegistry]:
        envs = [_StubStepEnv(episodes=[episode]) for episode in episodes]
        orchard_envs = [
            _StubOrchardEnv(
                env=env,
                success_steps=[success_step],
            )
            for env, success_step in zip(envs, success_steps, strict=True)
        ]
        registry = self.patch_runtime(
            monkeypatch,
            tasks=orchard_envs,
        )
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            seed=seed,
            episode_num=episode_num,
            max_steps=max_steps,
        )()
        return evaluator, envs[0], registry

    def build_queue_runtime(
        self, monkeypatch, *, task_type=_QueueTask, **task_options
    ):
        env = _StubStepEnv(episodes=[[_StepState() for _ in range(6)]])
        orchard = _StubOrchardEnv(env=env, success_steps=[])
        orchard.task = task_type(**task_options)
        self.patch_runtime(monkeypatch, tasks=[orchard])
        return env, orchard.task

    def evaluate_queue_with_metadata(
        self, monkeypatch, *, num_rounds=2, max_steps=6
    ):
        env, _ = self.build_queue_runtime(monkeypatch)
        env.record_manager = _StubRecordManager()
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=num_rounds,
            max_steps=max_steps,
        )().evaluate(_QueueChunkPolicy())
        return (
            result.episode_results[0],
            env.record_manager.recorded_episodes[0]["meta_dict"],
        )

    @pytest.mark.parametrize("max_steps", [1, 3, 4])
    def test_subtask_queue_metadata_rounds_keep_only_execution_fields(
        self, monkeypatch, max_steps
    ):
        episode, meta_dict = self.evaluate_queue_with_metadata(
            monkeypatch, max_steps=max_steps
        )
        second_started = max_steps == 4

        assert meta_dict["subtasks"] == [
            {
                "index": 1,
                "instruction": "actor_a to actor_b at step 0",
                "start_step": 1,
                "end_step": min(max_steps, 3),
                "success": True,
                "progress": 1.0,
            },
            {
                "index": 2,
                "instruction": (
                    "actor_b to actor_a at step 3" if second_started else None
                ),
                "start_step": 4 if second_started else None,
                "end_step": 4 if second_started else None,
                "success": second_started,
                "progress": 1.0 if second_started else 0.0,
            },
        ]
        assert all(
            {"targets", "metrics", "stage_scores", "checker_summary"}
            <= record.keys()
            for record in episode.metrics["subtasks"]
        )

    def test_subtask_queue_three_round_budget_keeps_unstarted_rounds(
        self, monkeypatch
    ):
        self.build_queue_runtime(monkeypatch)
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=3,
            max_steps=1,
        )().evaluate(_QueueChunkPolicy())
        episode = result.episode_results[0]

        assert (episode.success, episode.progress, episode.steps) == (
            False,
            pytest.approx(1 / 3),
            1,
        )
        assert [
            (
                record["instruction"],
                record["start_step"],
                record["end_step"],
                record["success"],
                record["progress"],
                record["stage_scores"],
                record["metrics"]["criteria_reached"],
            )
            for record in episode.metrics["subtasks"][1:]
        ] == [
            (None, None, None, False, 0.0, {"placed": 0.0}, {"placed": False})
        ] * 2
        assert (episode.stage_scores, episode.metrics["criteria_reached"]) == (
            {
                "subtask_1/placed": pytest.approx(1 / 3),
                "subtask_2/placed": 0.0,
                "subtask_3/placed": 0.0,
            },
            {
                "subtask_1/placed": True,
                "subtask_2/placed": False,
                "subtask_3/placed": False,
            },
        )

    @pytest.mark.parametrize("budgets", [None, [None, None], [None, 1]])
    def test_subtask_queue_chunk_completion_switches_after_last_old_action(
        self, monkeypatch, budgets
    ):
        env, _ = self.build_queue_runtime(monkeypatch)
        policy = _QueueChunkPolicy()
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            episode_num=1,
            num_rounds=2,
            max_steps=6,
            subtask_max_steps=budgets,
        )().evaluate(policy)
        episode = result.episode_results[0]

        assert (episode.success, episode.steps, episode.stop_reason) == (
            True,
            4,
            "success",
        )
        assert env.step_calls == [
            {"instruction": "actor_a to actor_b at step 0", "offset": 0},
            {"instruction": "actor_a to actor_b at step 0", "offset": 1},
            {"instruction": "actor_a to actor_b at step 0", "offset": 2},
            {"instruction": "actor_b to actor_a at step 3", "offset": 0},
        ]

    def test_subtask_queue_first_targets_are_bound_before_only_reset(
        self, monkeypatch
    ):
        env, _ = self.build_queue_runtime(monkeypatch)
        EvaluatorCfg(
            task_name="place_a2b", asset_root="/assets", num_rounds=2
        )().evaluate(_QueueSingleStepPolicy())

        assert env.reset_calls == [
            {
                "seed": 0,
                "role_bindings": {
                    "pick": TargetRef("actor_a"),
                    "place": TargetRef("actor_b"),
                },
            }
        ]

    def test_subtask_queue_single_step_policy_switches_without_query(
        self, monkeypatch
    ):
        env, _ = self.build_queue_runtime(monkeypatch)
        result = EvaluatorCfg(
            task_name="place_a2b", asset_root="/assets", num_rounds=2
        )().evaluate(_QueueSingleStepPolicy())
        episode = result.episode_results[0]

        assert episode.success is True
        assert [action["instruction"] for action in env.step_calls] == [
            "actor_a to actor_b at step 0",
            *["actor_b to actor_a at step 1"] * 3,
        ]

    @pytest.mark.parametrize(
        ("budgets", "success", "steps", "reason"),
        [
            ([1, 2], False, 3, "subtask_max_steps"),
            ([1, 3], True, 4, "success"),
        ],
    )
    def test_subtask_queue_round_budgets_counts_from_each_activation(
        self, monkeypatch, budgets, success, steps, reason
    ):
        self.build_queue_runtime(monkeypatch)
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=2,
            max_steps=6,
            subtask_max_steps=budgets,
        )().evaluate(_QueueSingleStepPolicy())
        episode = result.episode_results[0]

        assert (episode.success, episode.steps, episode.stop_reason) == (
            success,
            steps,
            reason,
        )
        assert [
            (record["max_step"], record["start_step"], record["end_step"])
            for record in episode.metrics["subtasks"]
        ] == [(1, 1, 1), (budgets[1], 2, steps)]

    @pytest.mark.parametrize("first_success_step", [1, 100])
    def test_subtask_queue_global_and_local_exhaustion_keeps_global_reason(
        self, monkeypatch, first_success_step
    ):
        env, task = self.build_queue_runtime(monkeypatch)
        task.success_steps = [first_success_step, 100]
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=2,
            max_steps=2,
            subtask_max_steps=[2, 2],
        )().evaluate(_QueueChunkPolicy())
        episode = result.episode_results[0]

        assert (episode.steps, episode.stop_reason) == (2, "max_steps")
        assert episode.metrics["subtasks"][1]["start_step"] is None

    @pytest.mark.parametrize("budgets", [[1, None], [1, 2]])
    def test_subtask_queue_round_budgets_are_in_recording_metadata(
        self, monkeypatch, budgets
    ):
        env, _ = self.build_queue_runtime(monkeypatch)
        env.record_manager = _StubRecordManager()
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=2,
            subtask_max_steps=budgets,
        )().evaluate(_QueueSingleStepPolicy())
        episode = result.episode_results[0]
        metadata = env.record_manager.recorded_episodes[0]["meta_dict"]

        assert [record["max_step"] for record in metadata["subtasks"]] == [
            record["max_step"] for record in episode.metrics["subtasks"]
        ]

    @pytest.mark.parametrize("next_budget", [None, 2])
    def test_subtask_queue_timeout_then_success_keeps_failed_round_result(
        self, monkeypatch, next_budget
    ):
        env, task = self.build_queue_runtime(monkeypatch)
        task.success_steps = [100, 4]
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=2,
            max_steps=6,
            subtask_max_steps=[2, next_budget],
        )().evaluate(_QueueChunkPolicy())
        episode = result.episode_results[0]

        assert (
            episode.success,
            episode.progress,
            episode.steps,
            episode.stop_reason,
            episode.metrics["task_progress_ordered"],
        ) == (False, 0.5, 4, "subtasks_completed", 0.0)
        assert [
            (
                record["success"],
                record["progress"],
                record["start_step"],
                record["end_step"],
                record["instruction"],
            )
            for record in episode.metrics["subtasks"]
        ] == [
            (False, 0.0, 1, 2, "actor_a to actor_b at step 0"),
            (True, 1.0, 3, 4, "actor_b to actor_a at step 2"),
        ]

    @pytest.mark.parametrize(
        (
            "success_steps",
            "num_rounds",
            "max_steps",
            "successes",
            "ordered",
            "reason",
        ),
        [
            ([1, 4], 2, 6, [True, False], 0.5, "subtask_max_steps"),
            ([100, 2], 2, 6, [False, True], 0.0, "subtasks_completed"),
            ([1, 2], 3, 6, [True, True, True], 1.0, "success"),
            ([1, 100], 3, 6, [True, False, True], 1 / 3, "subtasks_completed"),
            ([100, 2], 3, 6, [False, True, False], 0.0, "subtask_max_steps"),
            (
                [100, 100],
                3,
                6,
                [False, False, False],
                0.0,
                "subtask_max_steps",
            ),
            ([1, 2], 3, 2, [True, True, False], 2 / 3, "max_steps"),
        ],
    )
    def test_subtask_queue_round_outcomes_preserves_ordered_progress(
        self,
        monkeypatch,
        success_steps,
        num_rounds,
        max_steps,
        successes,
        ordered,
        reason,
    ):
        env, task = self.build_queue_runtime(monkeypatch)
        task.success_steps = success_steps
        env.record_manager = _StubRecordManager()
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=num_rounds,
            max_steps=max_steps,
            subtask_max_steps=[1] * num_rounds,
        )().evaluate(_QueueSingleStepPolicy())
        episode = result.episode_results[0]
        metadata = env.record_manager.recorded_episodes[0]["meta_dict"]

        assert (
            episode.success,
            episode.progress,
            episode.steps,
            episode.stop_reason,
            episode.metrics["task_progress_ordered"],
        ) == (
            all(successes),
            sum(successes) / num_rounds,
            min(max_steps, num_rounds),
            reason,
            ordered,
        )
        assert [
            record["success"] for record in episode.metrics["subtasks"]
        ] == successes
        assert metadata["task_progress_ordered"] == ordered

    @pytest.mark.parametrize(
        ("outcomes", "max_steps", "progress", "ordered"),
        [
            (
                [(True, 1.0), (False, 0.5), (True, 1.0), (False, 0.0)],
                4,
                0.625,
                0.375,
            ),
            (
                [(False, 0.5), (True, 1.0), (True, 1.0), (False, 0.0)],
                4,
                0.625,
                0.125,
            ),
            (
                [(False, 1.0), (True, 1.0), (True, 1.0), (True, 1.0)],
                4,
                1.0,
                0.25,
            ),
            (
                [(True, 1.0), (False, 0.5), (True, 1.0), (True, 1.0)],
                2,
                0.375,
                0.375,
            ),
        ],
        ids=[
            "four-round-example",
            "first-failure",
            "full-progress",
            "unstarted",
        ],
    )
    def test_subtask_queue_first_failure_includes_partial_ordered_progress(
        self, monkeypatch, outcomes, max_steps, progress, ordered
    ):
        env, _ = self.build_queue_runtime(
            monkeypatch, task_type=_ProgressQueueTask, outcomes=outcomes
        )
        env.record_manager = _StubRecordManager()

        episode = (
            EvaluatorCfg(
                task_name="place_a2b",
                asset_root="/assets",
                num_rounds=len(outcomes),
                max_steps=max_steps,
                subtask_max_steps=[1] * len(outcomes),
            )()
            .evaluate(_QueueSingleStepPolicy())
            .episode_results[0]
        )
        metadata = env.record_manager.recorded_episodes[0]["meta_dict"]

        assert (
            episode.success,
            episode.progress,
            episode.metrics["task_progress_ordered"],
        ) == (False, progress, ordered)
        assert (
            metadata["task_progress"],
            metadata["task_progress_ordered"],
        ) == (progress, ordered)

    @pytest.mark.parametrize("env_stop", [None, "terminated", "truncated"])
    def test_subtask_queue_final_budget_step_success_overrides_other_stops(
        self, monkeypatch, env_stop
    ):
        flags = {} if env_stop is None else {env_stop: True}
        env = _StubStepEnv(
            episodes=[[_StepState()] * 3 + [_StepState(**flags)]]
        )
        orchard = _StubOrchardEnv(env=env, success_steps=[])
        orchard.task = _QueueTask()
        self.patch_runtime(monkeypatch, tasks=[orchard])
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=2,
            max_steps=4,
            subtask_max_steps=[None, 1],
        )().evaluate(_QueueChunkPolicy())
        episode = result.episode_results[0]

        assert (episode.success, episode.steps, episode.stop_reason) == (
            True,
            4,
            "success",
        )

    @pytest.mark.parametrize(
        ("first_success_step", "stop_step", "local_limit"),
        [(1, 1, False), (1, 3, False), (100, 2, True)],
    )
    @pytest.mark.parametrize("stop_reason", ["terminated", "truncated"])
    def test_subtask_queue_env_stop_leaves_next_round_unstarted(
        self,
        monkeypatch,
        stop_reason,
        stop_step,
        local_limit,
        first_success_step,
    ):
        env = _StubStepEnv(
            episodes=[
                [_StepState() for _ in range(stop_step - 1)]
                + [_StepState(**{stop_reason: True})]
            ]
        )
        orchard = _StubOrchardEnv(env=env, success_steps=[])
        orchard.task = _QueueTask()
        orchard.task.success_steps[0] = first_success_step
        self.patch_runtime(monkeypatch, tasks=[orchard])
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=2,
            subtask_max_steps=[stop_step, None] if local_limit else None,
        )().evaluate(_QueueChunkPolicy())
        episode = result.episode_results[0]

        assert (episode.success, episode.steps, episode.stop_reason) == (
            False,
            stop_step,
            stop_reason,
        )
        assert (
            episode.metrics["subtasks"][0]["success"],
            episode.metrics["subtasks"][0]["end_step"],
        ) == (first_success_step == 1, stop_step)
        assert episode.metrics["subtasks"][1]["start_step"] is None

    @pytest.mark.parametrize(
        ("task_options", "message"),
        [
            ({"fixed_horizon": True}, "fixed_horizon"),
            ({"support_queue": False}, "_QueueTask"),
        ],
    )
    def test_subtask_queue_unsupported_task_raises_configuration_error(
        self,
        monkeypatch,
        task_options,
        message,
    ):
        env, _ = self.build_queue_runtime(monkeypatch, **task_options)
        with EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            episode_num=1,
            num_rounds=2,
        )() as evaluator:
            with pytest.raises(ValueError, match=message):
                evaluator.evaluate(_QueueSingleStepPolicy())

        assert env.step_calls == []

    def test_subtask_queue_runtime_error_preserves_following_episodes(
        self, monkeypatch
    ):
        class FailingEnv(_StubStepEnv):
            def step(self, action=None):
                if action is not None:
                    raise RuntimeError("simulation step failed")
                return super().step(action)

        envs = [
            FailingEnv(episodes=[[]]),
            _StubStepEnv(episodes=[[_StepState() for _ in range(4)]]),
        ]
        orchards = []
        for env in envs:
            orchard = _StubOrchardEnv(env=env, success_steps=[])
            orchard.task = _QueueTask()
            orchards.append(orchard)
        self.patch_runtime(monkeypatch, tasks=orchards)
        with EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=2,
            episode_num=2,
        )() as evaluator:
            result = evaluator.evaluate(_QueueSingleStepPolicy())

        assert [episode.stop_reason for episode in result.episode_results] == [
            "episode_error:RuntimeError",
            "success",
        ]

    def test_subtask_queue_single_round_keeps_declared_targets_and_metrics(
        self, monkeypatch
    ):
        env, _ = self.build_queue_runtime(monkeypatch)
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=1,
            max_steps=6,
        )().evaluate(_QueueChunkPolicy())
        episode = result.episode_results[0]

        assert (episode.success, episode.steps, episode.instruction) == (
            True,
            4,
            "actor_b to actor_a at step 0",
        )
        assert episode.metrics["criteria_reached"] == {"placed": True}
        assert "subtasks" not in episode.metrics

    def test_subtask_queue_incomplete_chunk_rollover_keeps_policy_state(
        self, monkeypatch
    ):
        env = _StubStepEnv(episodes=[[_StepState() for _ in range(8)]])
        orchard = _StubOrchardEnv(env=env, success_steps=[])
        orchard.task = _QueueTask()
        orchard.task.success_steps = [5, 8]
        self.patch_runtime(monkeypatch, tasks=[orchard])
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=2,
            max_steps=8,
        )().evaluate(_StatefulQueueChunkPolicy())

        assert (
            result.episode_results[0].success,
            result.episode_results[0].steps,
        ) == (True, 8)
        assert env.step_calls == [
            {
                "instruction": "actor_a to actor_b at step 0",
                "offset": offset,
                "session": 1,
            }
            for offset in [0, 1, 2, 0, 1, 2]
        ] + [
            {
                "instruction": "actor_b to actor_a at step 6",
                "offset": offset,
                "session": 2,
            }
            for offset in [0, 1]
        ]

    @pytest.mark.parametrize(
        "stop_reason",
        ["max_steps", "terminated", "truncated", "subtask_max_steps"],
    )
    def test_subtask_queue_unfinished_round_keeps_terminal_progress_snapshot(
        self, monkeypatch, stop_reason
    ):
        class PartialQueueTask(_QueueTask):
            def build_validator(self, context=None):
                store = MetricStore(
                    RoleScope.from_entities(("actor_a", "actor_b"))
                )
                return Validator(
                    criteria=[lambda env: True, lambda env: False],
                    criteria_name=["reached", "placed"],
                    context=context,
                    checker_suite=SceneCheckerSuite((_QueueChecker(),)),
                    metric_store=store,
                )

        flags = (
            {stop_reason: True}
            if stop_reason in ("terminated", "truncated")
            else {}
        )
        max_steps = 6 if stop_reason == "subtask_max_steps" else 3
        env = _StubStepEnv(
            episodes=[
                [_StepState() for _ in range(max_steps - 1)]
                + [_StepState(**flags)]
            ]
        )
        orchard = _StubOrchardEnv(env=env, success_steps=[])
        orchard.task = PartialQueueTask()
        self.patch_runtime(monkeypatch, tasks=[orchard])
        with EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=2,
            max_steps=max_steps,
            subtask_max_steps=[3, None],
        )() as evaluator:
            episode = evaluator.evaluate(_QueueChunkPolicy()).episode_results[
                0
            ]
        first = episode.metrics["subtasks"][0]

        assert (
            episode.success,
            episode.progress,
            episode.stop_reason,
            episode.steps,
            episode.metrics["task_progress_ordered"],
            first["progress"],
            first["end_step"],
            first["stage_scores"],
        ) == (
            False,
            0.5 if stop_reason == "subtask_max_steps" else 0.25,
            "max_steps" if stop_reason == "subtask_max_steps" else stop_reason,
            max_steps,
            0.25,
            0.5,
            3,
            {"reached": 0.5, "placed": 0.0},
        )
        assert first["checker_summary"]["global"] == {
            f"observed_step_{step}": True for step in (1, 2, 3)
        }
        if stop_reason == "subtask_max_steps":
            second = episode.metrics["subtasks"][1]
            assert (
                second["start_step"],
                second["end_step"],
                second["checker_summary"]["global"],
            ) == (
                4,
                6,
                {f"observed_step_{step}": True for step in (4, 5, 6)},
            )

    def test_subtask_queue_old_chunk_moves_target_keeps_success_snapshot(
        self, monkeypatch
    ):
        env = _MovingQueueEnv(episodes=[[_StepState() for _ in range(4)]])
        orchard = _StubOrchardEnv(env=env, success_steps=[])
        orchard.task = _TransientPlacementQueueTask()
        self.patch_runtime(monkeypatch, tasks=[orchard])
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=2,
            max_steps=4,
        )().evaluate(_QueueChunkPolicy())
        first = result.episode_results[0].metrics["subtasks"][0]

        assert (first["success"], first["progress"], first["end_step"]) == (
            True,
            1.0,
            3,
        )
        assert first["metrics"]["criteria_met_now"] == {"placed": True}
        assert first["checker_summary"]["global"] == {"observed_step_1": True}

    def evaluate_moving_queue(self, monkeypatch):
        env = _MovingQueueEnv(episodes=[[_StepState() for _ in range(6)]])
        orchard = _StubOrchardEnv(env=env, success_steps=[])
        orchard.task = _RelativeHeightQueueTask()
        self.patch_runtime(monkeypatch, tasks=[orchard])
        env.record_manager = _StubRecordManager()
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            num_rounds=2,
            max_steps=6,
        )().evaluate(_QueueChunkPolicy())
        return (
            result.episode_results[0],
            env.record_manager.recorded_episodes[0]["meta_dict"],
        )

    def test_subtask_queue_relative_height_uses_chunk_end_snapshot(
        self, monkeypatch
    ):
        episode, _ = self.evaluate_moving_queue(monkeypatch)

        assert (episode.success, episode.steps) == (True, 5)
        assert (
            episode.metrics["subtasks"][1]["start_step"],
            episode.metrics["subtasks"][1]["end_step"],
        ) == (4, 5)

    def test_subtask_queue_moving_scene_metadata_keeps_episode_initial_pose(
        self, monkeypatch
    ):
        _, meta_dict = self.evaluate_moving_queue(monkeypatch)

        assert meta_dict["init_position"]["actor_a"] == pytest.approx(
            [0.0, 0.1, 0.2, 1.0, 0.0, 0.0, 0.0]
        )
        assert meta_dict["final_position"]["actor_a"] == pytest.approx(
            [0.3, 0.4, 5.0, 1.0, 0.0, 0.0, 0.0]
        )

    def test_swap_resets_every_episode_of_a_scene_from_one_seed(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Swap scores instruction-following, which only holds if the
        # objects stay put: a fresh reset seed would move them and make
        # the target the second thing that changed.
        env = _StubStepEnv(episodes=[[_StepState()] for _ in range(4)])
        self.patch_runtime(
            monkeypatch,
            tasks=[
                _StubOrchardEnv(env=env, success_steps=[1] * 4)
                for _ in range(4)
            ],
        )

        EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            seed=100,
            episode_num=4,
            max_steps=1,
            swap=SwapConfig(enabled=True, swap_per_scene=2),
        )().evaluate(_StubPolicy())

        seeds = [call["seed"] for call in env.reset_calls]
        assert seeds == [100, 100, 101, 101]

    def test_without_swap_every_episode_gets_its_own_seed(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        env = _StubStepEnv(episodes=[[_StepState()] for _ in range(4)])
        self.patch_runtime(
            monkeypatch,
            tasks=[
                _StubOrchardEnv(env=env, success_steps=[1] * 4)
                for _ in range(4)
            ],
        )

        # Four distinct seeds also prove each episode got its own scene:
        # An explicit `swap_per_scene` of 2 must not leak into runs that
        # have swap disabled.
        EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            seed=100,
            episode_num=4,
            max_steps=1,
            swap=SwapConfig(enabled=False, swap_per_scene=2),
        )().evaluate(_StubPolicy())

        seeds = [call["seed"] for call in env.reset_calls]
        assert seeds == [100, 101, 102, 103]

    def test_cfg_instantiates_evaluator(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from robo_orchard_sim.pipeline.evaluator import (
            evaluator as evaluator_module,
        )

        monkeypatch.setattr(
            evaluator_module,
            "_create_asset_registry",
            lambda asset_root: f"registry:{asset_root}",
        )
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
        )()

        assert isinstance(evaluator, Evaluator)
        assert evaluator.cfg.task_name == "place_a2b"
        assert isinstance(evaluator.cfg.launch, LaunchConfig)
        assert evaluator.cfg.launch.headless is True
        assert evaluator.cfg.launch.enable_cameras is True
        assert evaluator.cfg.launch.virtual_display is False

    def test_task_runtime_is_built_lazily(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        orchard_env = _StubOrchardEnv(
            env=_StubStepEnv(episodes=[[_StepState()]]),
            success_steps=[1],
        )
        registry = self.patch_runtime(
            monkeypatch,
            tasks=[orchard_env],
        )

        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
        )()

        assert registry.build_calls == []
        assert _StubLauncher.created == []
        assert _StubEnvContextManager.created == []

        evaluator._ensure_env()

        assert registry.build_calls == ["place_a2b"]
        assert _StubLauncher.created[0].kwargs == {
            "headless": True,
            "enable_cameras": True,
            "virtual_display": False,
        }
        assert len(_StubLauncher.created) == 1
        assert len(_StubEnvContextManager.created) == 1

    def test_run_with_runtime_uses_external_sim_app_without_launcher(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        evaluator, _, _ = self.build_evaluator(
            monkeypatch,
            episodes=[[_StepState()]],
            success_steps=[1],
            episode_num=1,
            max_steps=1,
        )

        result = evaluator.run_with_runtime(
            _StubPolicy(),
            runtime=EvaluationRuntime(sim_app="external-sim-app"),
        )

        assert result.success_rate == 1.0
        assert _StubLauncher.created == []
        assert len(_StubEnvContextManager.created) == 1
        assert _StubEnvContextManager.created[0].exit_calls == 1

    def test_task_suite_runtime_helpers_import_successfully(self) -> None:
        from robo_orchard_sim import benchmark

        assert callable(benchmark.build_task)
        assert not hasattr(benchmark, "resolve_launch_kwargs")

    def test_policy_cfg_is_instantiated_once_per_evaluate(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        evaluator, _, _ = self.build_evaluator(
            monkeypatch,
            episodes=[
                [_StepState()],
                [_StepState()],
            ],
            success_steps=[1, 1],
            episode_num=2,
            max_steps=1,
        )
        policy_cfg = _StubPolicyCfg()

        evaluator.evaluate(policy_cfg)

        assert policy_cfg.factory_calls == 1

    def test_evaluate_builds_task_per_episode_with_incrementing_seed(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from robo_orchard_sim.pipeline.evaluator import (
            evaluator as evaluator_module,
        )

        class _StubManualRecordControllerCfg:
            def __init__(self, max_wait_step: int | None = None) -> None:
                self.max_wait_step = max_wait_step

        build_task_seeds: list[str] = []

        def build_task(
            task_name: str,
            *,
            resolver: object | None = None,
            config_path: str | None = None,
        ) -> _StubOrchardEnv:
            del task_name, config_path
            build_task_seeds.append(getattr(resolver, "rng", "<missing>"))
            env = _StubStepEnv(
                episodes=[
                    [_StepState()],
                    [_StepState()],
                    [_StepState()],
                ]
            )
            return _StubOrchardEnv(env=env, success_steps=[1, 1, 1])

        self.patch_runtime(monkeypatch, tasks=[])
        monkeypatch.setattr(
            evaluator_module,
            "_get_task_builder",
            lambda: build_task,
        )
        record_module = types.ModuleType(
            "robo_orchard_sim.ext.envs.managers.record"
        )
        record_module.__path__ = []
        record_module.ManualRecordControllerCfg = (
            _StubManualRecordControllerCfg
        )
        envs_module = types.ModuleType("robo_orchard_sim.ext.envs")
        envs_module.__path__ = []
        managers_module = types.ModuleType(
            "robo_orchard_sim.ext.envs.managers"
        )
        managers_module.__path__ = []
        envs_module_name = "robo_orchard_sim.ext.envs"
        monkeypatch.setitem(sys.modules, envs_module_name, envs_module)
        monkeypatch.setitem(
            sys.modules,
            "robo_orchard_sim.ext.envs.managers",
            managers_module,
        )
        monkeypatch.setitem(
            sys.modules,
            "robo_orchard_sim.ext.envs.managers.record",
            record_module,
        )

        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            seed=7,
            episode_num=3,
            max_steps=1,
            enable_recording=True,
            record_dir="logs/eval_records",
        )()

        result = evaluator.evaluate(_StubPolicy())

        assert build_task_seeds == ["rng:7", "rng:8", "rng:9"]
        assert result.episode_num == 3
        assert [episode.stop_reason for episode in result.episode_results] == [
            "success",
            "success",
            "success",
        ]

    def test_evaluate_single_episode_passes_runtime_robot_context_to_task(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        orchard_env = _StubOrchardEnv(
            env=_StubStepEnv(episodes=[[_StepState()]]),
            success_steps=[1],
        )
        self.patch_runtime(monkeypatch, tasks=[orchard_env])
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
        )()

        evaluator.evaluate(_StubPolicy())

        context = orchard_env.task.validator_contexts[0]
        assert context is not None
        assert context.robot is not None
        assert context.robot.robot_name == "robots/dualarm_piperx"
        assert context.robot.ee_links == ("left_link6", "right_link6")
        assert [spec.name for spec in context.robot.gripper_joints] == [
            "left_joint7",
            "left_joint8",
            "right_joint7",
            "right_joint8",
        ]

    def test_policy_is_reset_between_episodes(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        evaluator, _, _ = self.build_evaluator(
            monkeypatch,
            episodes=[
                [_StepState()],
                [_StepState()],
                [_StepState()],
            ],
            success_steps=[1, 1, 1],
            episode_num=3,
            max_steps=1,
        )
        policy = _StubPolicy()

        evaluator.evaluate(policy)

        assert policy.reset_calls == 3

    def test_evaluate_without_recording_reloads_env_for_each_episode(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        first_env = _StubStepEnv(
            episodes=[
                [_StepState()],
                [_StepState()],
                [_StepState()],
            ]
        )
        second_env = _StubStepEnv(episodes=[[_StepState()]])
        third_env = _StubStepEnv(episodes=[[_StepState()]])

        registry = self.patch_runtime(
            monkeypatch,
            tasks=[
                _StubOrchardEnv(env=first_env, success_steps=[1, 1, 1]),
                _StubOrchardEnv(env=second_env, success_steps=[1]),
                _StubOrchardEnv(env=third_env, success_steps=[1]),
            ],
        )
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            seed=3,
            episode_num=3,
            max_steps=1,
        )()

        evaluator.evaluate(_StubPolicy())

        # _StubTask declares pick/place roles, so each reset carries the
        # bindings picked for that episode rather than falling back to
        # None.
        stub_bindings = {
            "pick": TargetRef(scene_name="actor_a"),
            "place": TargetRef(scene_name="actor_b"),
        }
        assert first_env.reset_calls == [
            {"seed": 3, "role_bindings": stub_bindings}
        ]
        assert second_env.reset_calls == [
            {"seed": 4, "role_bindings": stub_bindings}
        ]
        assert third_env.reset_calls == [
            {"seed": 5, "role_bindings": stub_bindings}
        ]
        assert registry.build_calls == [
            "place_a2b",
            "place_a2b",
            "place_a2b",
        ]
        assert [
            build_kwargs["resolver"].rng
            for build_kwargs in registry.build_kwargs
        ] == [
            "rng:3",
            "rng:4",
            "rng:5",
        ]

    def test_checker_summary_non_target_facts_are_persisted_before_dwell(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        import json
        from dataclasses import asdict

        from robo_orchard_sim.task_components.validators.base import Validator
        from robo_orchard_sim.task_components.validators.checkers import (
            SceneCheckerSuite,
        )
        from robo_orchard_sim.task_components.validators.metrics import (
            DwellMetricSelector,
            EntityMetricSelector,
            MetricStore,
            SceneMetrics,
        )
        from robo_orchard_sim.task_components.validators.role_scope import (
            RoleScope,
        )

        class SceneChecker:
            def evaluate(self, env, context, scope, env_idx=0):
                return SceneMetrics(
                    unary={
                        "reached": {
                            "actor_a": env.current_step == 1,
                            "actor_b": False,
                        },
                        "lifted": {"actor_a": False, "actor_b": True},
                    }
                )

            def reset(self):
                pass

        env = _StubStepEnv(episodes=[[_StepState(), _StepState()]])
        orchard = _StubOrchardEnv(env=env, success_steps=[99])
        store = MetricStore(RoleScope.from_entities(("actor_a", "actor_b")))

        def build_validator(context=None):
            return Validator(
                context=context,
                metric_store=store,
                checker_suite=SceneCheckerSuite((SceneChecker(),)),
                criteria=[
                    DwellMetricSelector(
                        EntityMetricSelector(
                            metric_store=store,
                            entity_id="actor_a",
                            metric="reached",
                        ),
                        15,
                    )
                ],
                criteria_name=["reach"],
            )

        orchard.task.build_validator = build_validator
        self.patch_runtime(monkeypatch, tasks=[orchard])
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=2,
        )().evaluate(_StubPolicy())
        path = tmp_path / "eval_result.json"
        path.write_text(json.dumps(asdict(result), indent=2) + "\n")
        episode = json.loads(path.read_text())["episode_results"][0]
        assert episode["checker_summary"]["unary"] == {
            "reached": {"actor_a": True, "actor_b": False},
            "lifted": {"actor_a": False, "actor_b": True},
        }
        assert episode["metrics"]["criteria_reached"]["reach"] is False

    def test_episode_stops_on_success_before_env_done(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        evaluator, env, _ = self.build_evaluator(
            monkeypatch,
            episodes=[
                [
                    _StepState(),
                    _StepState(),
                    _StepState(),
                ]
            ],
            success_steps=[1],
            episode_num=1,
            max_steps=3,
        )

        result = evaluator.evaluate(_StubPolicy())

        assert result.episode_results[0].stop_reason == "success"
        assert len(env.step_calls) == 1

    @pytest.mark.parametrize(
        ("placed_by_frame", "stop_reason", "steps", "progress"),
        [
            ([{2, 3}, {0, 1, 2, 3}, set()], "success", 2, 1.0),
            ([set(), {0, 1}, {0, 1, 2, 3}], "success", 3, 1.0),
            ([{3}, {0, 1}, {0, 1, 2}], "max_steps", 3, 0.75),
        ],
        ids=["early-success", "last-step-success", "timeout-ignores-history"],
    )
    def test_sorting_episode_frame_sequence_reports_terminal_result(
        self, monkeypatch, placed_by_frame, stop_reason, steps, progress
    ):
        from robo_orchard_sim.orchard_env.task_templates.sorting_score import (
            SortingValidator,
        )

        goals = tuple((f"item_{index}", "tray") for index in range(4))
        env = _StubStepEnv(episodes=[[_StepState() for _ in placed_by_frame]])
        orchard = _StubOrchardEnv(env=env, success_steps=[])

        def observe(env, context, scope, env_idx=0):
            current = placed_by_frame[env.current_step - 1]
            return SceneMetrics(
                unary={"contacted": {item: False for item, _ in goals}},
                binary={
                    "within_xy": {
                        goal: index in current
                        for index, goal in enumerate(goals)
                    }
                },
            )

        def build_validator(context=None):
            validator = SortingValidator(goals, context=context)
            validator.checker_suite = SimpleNamespace(
                evaluate=observe, reset=lambda: None
            )
            return validator

        orchard.task.build_validator = build_validator
        self.patch_runtime(monkeypatch, tasks=[orchard])
        result = EvaluatorCfg(
            task_name="sorting",
            asset_root="/tmp/assets",
            max_steps=len(placed_by_frame),
        )().evaluate(_StubPolicy())
        episode = result.episode_results[0]
        assert (
            episode.success,
            episode.stop_reason,
            len(env.step_calls),
            episode.progress,
            episode.metrics["criteria_reached"],
        ) == (
            stop_reason == "success",
            stop_reason,
            steps,
            progress,
            {
                item: index in placed_by_frame[steps - 1]
                for index, (item, _) in enumerate(goals)
            },
        )

    @pytest.mark.parametrize(
        ("stop_reason", "terminated", "truncated"),
        [
            ("terminated", True, False),
            ("truncated", False, True),
        ],
    )
    def test_episode_stops_on_terminated_or_truncated(
        self,
        monkeypatch: pytest.MonkeyPatch,
        stop_reason: str,
        terminated: bool,
        truncated: bool,
    ) -> None:
        evaluator, _, _ = self.build_evaluator(
            monkeypatch,
            episodes=[
                [_StepState(terminated=terminated, truncated=truncated)]
            ],
            success_steps=[99],
            episode_num=1,
            max_steps=3,
        )

        result = evaluator.evaluate(_StubPolicy())

        assert result.episode_results[0].stop_reason == stop_reason

    def test_counterfactual_episode_done_signal_runs_horizon_and_finalizes(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        env = _StubStepEnv(
            episodes=[
                [
                    _StepState(terminated=True),
                    _StepState(truncated=True),
                    _StepState(),
                ]
            ]
        )
        orchard_env = _StubOrchardEnv(env=env, success_steps=[1])
        orchard_env.task.build_validator = lambda context=None: (
            _StubCounterfactualValidator()
        )
        self.patch_runtime(monkeypatch, tasks=[orchard_env])
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=3,
        )()

        result = evaluator.evaluate(_StubPolicy())

        episode = result.episode_results[0]
        assert (
            episode.success,
            episode.steps,
            episode.stop_reason,
            episode.metrics["counterfactual"],
        ) == (True, 3, "max_steps", {"finalized": True})

    def test_step_data_recording_fixed_horizon_uses_finalized_progress(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = _StubStepEnv(episodes=[[_StepState() for _ in range(3)]])
        orchard = _StubOrchardEnv(env=env, success_steps=[1])
        orchard.task.build_validator = lambda context=None: (
            _StubCounterfactualValidator()
        )
        self.patch_runtime(monkeypatch, tasks=[orchard])
        record_module = types.ModuleType(
            "robo_orchard_sim.ext.envs.managers.record"
        )
        record_module.ManualRecordControllerCfg = SimpleNamespace
        monkeypatch.setitem(sys.modules, record_module.__name__, record_module)
        EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/assets",
            max_steps=3,
            enable_recording=True,
        )().evaluate(_StubPolicy())

        metadata = env.record_manager.recorded_episodes[0]["meta_dict"]
        recorded_progress = [
            frame["step"]["data"]["task_progress"]
            for frame in env.record_manager.recorded_steps
        ]
        assert (recorded_progress, metadata["task_progress"]) == (
            [0.0, 0.0, 1.0],
            1.0,
        )

    def test_evaluate_empty_instruction_passes_empty_text_to_policy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = _StubStepEnv(episodes=[[_StepState()]])
        orchard = _StubOrchardEnv(env=env, success_steps=[1])
        orchard.task.instruction = InstructionWrapper("empty")
        orchard.task.build_instruction_context = (
            lambda env, actor_description_seed, context=None: {}
        )
        self.patch_runtime(monkeypatch, tasks=[orchard])
        policy = _ObservationCapturingPolicy()
        EvaluatorCfg(
            task_name="place_a2b", asset_root="/assets", max_steps=1
        )().evaluate(policy)

        assert policy.observations_seen[0]["instruction"] == ""

    def test_evaluator_can_be_reused_for_multiple_evaluate_calls(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        first_env = _StubStepEnv(episodes=[[_StepState()]])
        second_env = _StubStepEnv(episodes=[[_StepState()]])
        registry = self.patch_runtime(
            monkeypatch,
            tasks=[
                _StubOrchardEnv(env=first_env, success_steps=[1]),
                _StubOrchardEnv(env=second_env, success_steps=[1]),
            ],
        )
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
        )()
        policy_a = _StubPolicy()
        policy_b = _StubPolicy()

        first = evaluator.evaluate(policy_a)
        second = evaluator.evaluate(policy_b)

        assert first.episode_num == 1
        assert second.episode_num == 1
        assert policy_a.reset_calls == 1
        assert policy_b.reset_calls == 1
        stub_bindings = {
            "pick": TargetRef(scene_name="actor_a"),
            "place": TargetRef(scene_name="actor_b"),
        }
        assert first_env.reset_calls == [
            {"seed": 0, "role_bindings": stub_bindings}
        ]
        assert second_env.reset_calls == [
            {"seed": 0, "role_bindings": stub_bindings}
        ]
        assert registry.build_calls == [
            "place_a2b",
            "place_a2b",
        ]

        evaluator.close()

    def test_evaluate_uses_evaluator_cfg_to_build_task_behavior(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path,
    ) -> None:
        from robo_orchard_sim.pipeline.evaluator import (
            evaluator as evaluator_module,
        )

        success_task = _StubOrchardEnv(
            env=_StubStepEnv(episodes=[[_StepState()]]),
            success_steps=[1],
        )
        fallback_task = _StubOrchardEnv(
            env=_StubStepEnv(episodes=[[_StepState()]]),
            success_steps=[99],
        )
        config_path = tmp_path / "task.yaml"
        config_path.write_text("task: place_a2b\n", encoding="utf-8")

        self.patch_runtime(monkeypatch, tasks=[fallback_task])

        def build_task(
            task_name: str,
            *,
            resolver: object | None = None,
            config_path: str | None = None,
        ) -> _StubOrchardEnv:
            if (
                task_name == "place_a2b"
                and config_path == str(config_path_obj)
                and getattr(resolver, "registry", None)
                == "registry:/tmp/assets"
                and getattr(resolver, "rng", None) == "rng:0"
            ):
                return success_task
            return fallback_task

        config_path_obj = config_path.resolve()
        monkeypatch.setattr(
            evaluator_module,
            "_get_task_builder",
            lambda: build_task,
        )
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            task_config_path=str(config_path),
            episode_num=1,
            max_steps=1,
        )()

        result = evaluator.evaluate(_StubPolicy())

        assert result.episode_results[0].stop_reason == "success"

    @pytest.mark.parametrize("enabled", [False, True])
    @pytest.mark.parametrize("limit", [None, 0, 10])
    @pytest.mark.parametrize("per_scene", [1, 3])
    def test_evaluate_recording_limit_preserves_all_episode_results(
        self,
        monkeypatch: pytest.MonkeyPatch,
        limit: int | None,
        per_scene: int,
        enabled: bool,
    ) -> None:
        envs = [
            _StubStepEnv(episodes=[[_StepState()]] * per_scene)
            for _ in range(12 // per_scene)
        ]
        self.patch_runtime(
            monkeypatch,
            tasks=[
                _StubOrchardEnv(env=env, success_steps=[1] * per_scene)
                for env in envs
            ],
        )
        record_module = types.ModuleType(
            "robo_orchard_sim.ext.envs.managers.record"
        )
        record_module.ManualRecordControllerCfg = SimpleNamespace
        monkeypatch.setitem(sys.modules, record_module.__name__, record_module)
        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=12,
            max_steps=1,
            enable_recording=enabled,
            num_record=limit,
            swap=SwapConfig(enabled=True, swap_per_scene=per_scene),
        )().evaluate(_StubPolicy())

        count = (12 if limit is None else limit) if enabled else 0
        assert (
            ["record_dir" in ep.metrics for ep in result.episode_results],
            [env.record_manager is not None for env in envs],
        ) == (
            [i < count for i in range(12)],
            [i * per_scene < count for i in range(len(envs))],
        )
        assert [(ep.steps, ep.success) for ep in result.episode_results] == [
            (1, True)
        ] * 12
        assert (
            sum(
                "data" in frame["step"]
                for env in envs
                if env.record_manager is not None
                for frame in env.record_manager.recorded_steps
            )
            == count
        )

    def test_evaluate_configures_recording_when_enabled(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from robo_orchard_sim.pipeline.evaluator import (
            evaluator as evaluator_module,
        )

        explicit_env = _StubStepEnv(episodes=[[_StepState()]])
        explicit_task = _StubOrchardEnv(env=explicit_env, success_steps=[1])
        self.patch_runtime(monkeypatch, tasks=[explicit_task])

        class _FixedDateTime:
            @staticmethod
            def now():
                from datetime import datetime

                return datetime(2026, 5, 8, 12, 34, 56, 789000)

        def _fake_open_scene(
            self,
            *,
            scene_idx: int,
            scene_seed: int,
        ) -> _StubStepEnv:
            if self._task is None:
                self._task = self._build_task_from_cfg(seed=scene_seed)
            self._task.configure_recording(
                file_path=self._scene_record_dir(
                    scene_idx=scene_idx,
                    seed=scene_seed,
                ),
                controller=SimpleNamespace(
                    max_wait_step=self.cfg.max_settle_steps
                ),
            )
            return self._open_env(task=self._task)

        monkeypatch.setattr(evaluator_module, "datetime", _FixedDateTime)
        monkeypatch.setattr(
            Evaluator,
            "_open_scene",
            _fake_open_scene,
        )
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            enable_recording=True,
            record_dir="logs/eval_records",
            episode_num=1,
            max_steps=1,
        )()

        evaluator.evaluate(_StubPolicy())

        assert explicit_env.record_manager is not None
        assert explicit_env.record_manager.file_path == (
            "logs/eval_records/place_a2b_20260508_123456_789/scene_0000_seed_0"
        )
        assert explicit_env.record_manager.start_record_calls == 1

    def test_evaluate_recording_uses_task_timestamp_and_episode_seed_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from robo_orchard_sim.pipeline.evaluator import (
            evaluator as evaluator_module,
        )

        explicit_env = _StubStepEnv(episodes=[[_StepState()]])
        explicit_task = _StubOrchardEnv(env=explicit_env, success_steps=[1])
        self.patch_runtime(monkeypatch, tasks=[explicit_task])

        class _FixedDateTime:
            @staticmethod
            def now():
                from datetime import datetime

                return datetime(2026, 5, 8, 12, 34, 56, 789000)

        def _fake_open_scene(
            self,
            *,
            scene_idx: int,
            scene_seed: int,
        ) -> _StubStepEnv:
            if self._task is None:
                self._task = self._build_task_from_cfg(seed=scene_seed)
            self._task.configure_recording(
                file_path=self._scene_record_dir(
                    scene_idx=scene_idx,
                    seed=scene_seed,
                ),
                controller=SimpleNamespace(
                    max_wait_step=self.cfg.max_settle_steps
                ),
            )
            return self._open_env(task=self._task)

        monkeypatch.setattr(evaluator_module, "datetime", _FixedDateTime)
        monkeypatch.setattr(
            Evaluator,
            "_open_scene",
            _fake_open_scene,
        )
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            enable_recording=True,
            record_dir="logs/eval_records",
            episode_num=1,
            max_steps=1,
            seed=7,
        )()

        result = evaluator.evaluate(_StubPolicy())

        assert explicit_env.record_manager is not None
        assert (
            explicit_env.record_manager.file_path,
            result.episode_results[0].metrics["record_dir"],
        ) == (
            "logs/eval_records/place_a2b_20260508_123456_789/scene_0000_seed_7",
            "logs/eval_records/place_a2b_20260508_123456_789/"
            "scene_0000_seed_7/episode_0000_seed_7",
        )

    def test_episode_waits_for_scene_to_settle_before_evaluation(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        moving = torch.tensor(
            [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0]]
        )
        still = torch.tensor(
            [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        )
        env = _StubSettlingEnv(
            episodes=[[_StepState()]],
            settle_states=[
                {"objects/cube": moving},
                {"objects/cube": still},
            ],
        )
        orchard_env = _StubOrchardEnv(env=env, success_steps=[1])
        self.patch_runtime(monkeypatch, tasks=[orchard_env])
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
            max_settle_steps=3,
        )()

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            result = evaluator.evaluate(_StubPolicy())

        assert result.episode_results[0].stop_reason == "success"
        assert env.step_calls == [{"joint_action": 1}]
        assert len(record) == 0

    def test_episode_policy_input_simulation_clock_preserves_step_time(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = _StubStepEnv(episodes=[[_StepState()] * 3])
        orchard_env = _StubOrchardEnv(env=env, success_steps=[3])
        self.patch_runtime(monkeypatch, tasks=[orchard_env])
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=3,
        )()
        policy = _ObservationCapturingPolicy()

        evaluator.evaluate(policy)

        assert [
            (obs["timestamp_s"], obs["control_dt_s"])
            for obs in policy.observations_seen
        ] == [(0.0, 0.04), (0.04, 0.04), (0.08, 0.04)]

    def test_episode_policy_input_canonicalizes_and_translates_action(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        class _CanonicalPolicy(PolicyMixin):
            def __init__(self) -> None:
                self.seen_inputs: list[CanonicalPolicyInput] = []

            def reset(self) -> None:
                return None

            def act(
                self,
                observations: CanonicalPolicyInput,
            ) -> UnifiedJointCommand:
                self.seen_inputs.append(observations)
                return UnifiedJointCommand.from_specs(
                    torch.tensor([[1.0, 2.0]], dtype=torch.float32),
                    ["joint1", "joint2"],
                )

        env = _StubStepEnv(episodes=[[_StepState()]])
        orchard_env = _StubOrchardEnv(env=env, success_steps=[1])
        self.patch_runtime(monkeypatch, tasks=[orchard_env])
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
        )()
        policy = _CanonicalPolicy()

        evaluator.evaluate(policy)

        assert isinstance(policy.seen_inputs[0], CanonicalPolicyInput)
        assert policy.seen_inputs[0].cameras == {}
        assert policy.seen_inputs[0].manipulators == {}
        assert torch.equal(
            env.step_calls[0]["translated_joint_action"],
            torch.tensor([[1.0, 2.0]], dtype=torch.float32),
        )
        assert env.step_calls[0]["joint_names"] == ("joint1", "joint2")

    def test_episode_settle_timeout_prints_unsettled_asset_report(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        def _rot(theta_deg: float) -> torch.Tensor:
            half = math.radians(theta_deg) / 2.0
            state = torch.zeros((1, 13))
            state[:, 3] = math.cos(half)
            state[:, 6] = math.sin(half)
            return state

        # Pose keeps changing across settle frames, so the assets never reach
        # a stationary streak and are reported as unsettled at timeout.
        env = _StubSettlingEnv(
            episodes=[[_StepState()]],
            settle_states=[
                {"objects/cube": _rot(0.0), "robots/arm": _rot(0.0)},
                {"objects/cube": _rot(10.0), "robots/arm": _rot(10.0)},
            ],
        )
        orchard_env = _StubOrchardEnv(env=env, success_steps=[1])
        self.patch_runtime(monkeypatch, tasks=[orchard_env])
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
            max_settle_steps=2,
        )()

        evaluator.evaluate(_StubPolicy())

        captured = capsys.readouterr()
        assert "name=objects/cube, rot_offset=" in captured.out
        assert "name=robots/arm, rot_offset=" in captured.out

    def test_episode_passes_instruction_wrapped_with_observations_to_policy(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        moving = torch.tensor(
            [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0]]
        )
        still = torch.tensor(
            [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        )
        env = _StubSettlingEnv(
            episodes=[[_StepState()]],
            settle_states=[
                {"objects/cube": moving},
                {"objects/cube": still},
            ],
        )
        orchard_env = _StubOrchardEnv(env=env, success_steps=[1])
        orchard_env.task.instruction = _StubInstruction(
            actor_description_mode="seen"
        )
        self.patch_runtime(monkeypatch, tasks=[orchard_env])

        class _FakeInstructionActor:
            def __init__(self, name: str) -> None:
                self.name = name

        def _fake_from_rigid_object(
            rigid_object: Any,
            actor_description_mode: str = "raw",
            actor_description_seed: int | None = None,
        ) -> _FakeInstructionActor:
            del actor_description_mode, actor_description_seed
            return _FakeInstructionActor(rigid_object.cfg.uuid)

        monkeypatch.setattr(
            InstructionActor,
            "from_rigid_object",
            staticmethod(_fake_from_rigid_object),
        )
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
            max_settle_steps=3,
        )()
        policy = _ObservationCapturingPolicy()

        evaluator.evaluate(policy)

        assert policy.observations_seen[0]["instruction"] == (
            "instruction-template-0-actor-0"
        )
        assert policy.observations_seen[0]["cameras"] == {}
        assert policy.observations_seen[0]["manipulators"] == {}

    def test_evaluate_with_instruction_prints_instruction_text(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        env = _StubStepEnv(episodes=[[_StepState()]])
        orchard_env = _StubOrchardEnv(env=env, success_steps=[1])
        orchard_env.task.instruction = _StubInstruction(
            actor_description_mode="seen"
        )
        self.patch_runtime(monkeypatch, tasks=[orchard_env])

        class _FakeInstructionActor:
            def __init__(self, name: str) -> None:
                self.name = name

        def _fake_from_rigid_object(
            rigid_object: Any,
            actor_description_mode: str = "raw",
            actor_description_seed: int | None = None,
        ) -> _FakeInstructionActor:
            del actor_description_mode, actor_description_seed
            return _FakeInstructionActor(rigid_object.cfg.uuid)

        monkeypatch.setattr(
            InstructionActor,
            "from_rigid_object",
            staticmethod(_fake_from_rigid_object),
        )

        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
        )()

        evaluator.evaluate(_StubPolicy())

        captured = capsys.readouterr()
        assert "instruction: instruction-template-0-actor-0" in captured.out

    def test_evaluator_without_recording_returns_instruction_and_stage_scores(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from robo_orchard_sim.task_components.validators.base import Validator

        env = _StubStepEnv(episodes=[[_StepState()]])
        orchard = _StubOrchardEnv(env=env, success_steps=[99])
        orchard.task.instruction = _StubInstruction()
        orchard.task.build_instruction_context = lambda env, **kwargs: {}
        orchard.task.build_validator = lambda context: Validator(
            criteria=[lambda env: True, lambda env: False],
            criteria_name=["reach", "lift"],
        )
        self.patch_runtime(monkeypatch, tasks=[orchard])
        policy = _ObservationCapturingPolicy()

        result = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/unused/assets",
            episode_num=1,
            max_steps=1,
            enable_recording=False,
        )().evaluate(policy)
        episode = result.episode_results[0]

        assert (episode.instruction, episode.stage_scores) == (
            policy.observations_seen[0]["instruction"],
            {"reach": 0.5, "lift": 0.0},
        )

    def test_reload_env_reuses_launcher_and_rebuilds_env_runtime(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        first_env = _StubStepEnv(episodes=[[_StepState()]])
        second_env = _StubStepEnv(episodes=[[_StepState()]])
        registry = self.patch_runtime(
            monkeypatch,
            tasks=[
                _StubOrchardEnv(env=first_env, success_steps=[1]),
                _StubOrchardEnv(env=second_env, success_steps=[1]),
            ],
        )
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
            launch=LaunchConfig(
                headless=False,
                enable_cameras=False,
                virtual_display=True,
            ),
        )()

        opened_env = evaluator._ensure_env()
        first_context = _StubEnvContextManager.created[-1]
        reloaded_env = evaluator._reload_env()
        second_context = _StubEnvContextManager.created[-1]
        launcher = _StubLauncher.created[0]

        assert opened_env is first_env
        assert reloaded_env is second_env
        assert first_context.exit_calls == 1
        assert second_context.enter_calls == 1
        assert launcher.kwargs == {
            "headless": False,
            "enable_cameras": False,
            "virtual_display": True,
        }
        assert registry.build_calls == ["place_a2b", "place_a2b"]
        assert len(_StubLauncher.created) == 1

        evaluator.close()

        assert second_context.exit_calls == 1
        assert launcher.close_calls == 1

    def test_episode_records_meta_dict_via_episode_user_data(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        evaluator, env, _ = self.build_evaluator(
            monkeypatch,
            episodes=[[_StepState()]],
            success_steps=[1],
            episode_num=1,
            max_steps=1,
            seed=7,
        )
        env.record_manager = _StubRecordManager()

        evaluator.evaluate(_StubPolicy())

        assert env.record_manager.recorded_episodes == [
            {
                "meta_dict": {
                    "init_position": {
                        "actor_a": [0.0, 0.1, 0.2, 1.0, 0.0, 0.0, 0.0],
                        "actor_b": [1.0, 1.1, 1.2, 1.0, 0.0, 0.0, 0.0],
                    },
                    "final_position": {
                        "actor_a": [0.3, 0.4, 0.5, 1.0, 0.0, 0.0, 0.0],
                        "actor_b": [1.3, 1.4, 1.5, 1.0, 0.0, 0.0, 0.0],
                    },
                    "actors": {
                        "actor_a": {
                            "actor_category": "apple",
                            "actor_type": "fruit",
                            "actor_uuid": "uuid-apple",
                            "bbox": None,
                        },
                        "actor_b": {
                            "actor_category": "basket",
                            "actor_type": "container",
                            "actor_uuid": "uuid-basket",
                            "bbox": None,
                        },
                    },
                    "task_success": 1.0,
                    "task_progress": 1.0,
                }
            }
        ]

    def test_episode_records_instruction_rendered_from_rigid_objects(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        env = _StubStepEnv(episodes=[[_StepState()]])
        orchard_env = _StubOrchardEnv(env=env, success_steps=[1])
        orchard_env.task.instruction = _StubInstruction(
            actor_description_mode="seen"
        )
        self.patch_runtime(monkeypatch, tasks=[orchard_env])
        env.record_manager = _StubRecordManager()

        from_rigid_object_calls: list[dict[str, Any]] = []

        class _FakeInstructionActor:
            def __init__(self, name: str) -> None:
                self.name = name

        def _fake_from_rigid_object(
            rigid_object: Any,
            actor_description_mode: str = "raw",
            actor_description_seed: int | None = None,
        ) -> _FakeInstructionActor:
            from_rigid_object_calls.append(
                {
                    "rigid_object": rigid_object,
                    "actor_description_mode": actor_description_mode,
                    "actor_description_seed": actor_description_seed,
                }
            )
            return _FakeInstructionActor(rigid_object.cfg.uuid)

        monkeypatch.setattr(
            InstructionActor,
            "from_rigid_object",
            staticmethod(_fake_from_rigid_object),
        )

        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
            seed=7,
        )()

        evaluator.evaluate(_StubPolicy())

        assert [
            call["actor_description_seed"] for call in from_rigid_object_calls
        ] == [7, 7]
        assert [
            call["actor_description_mode"] for call in from_rigid_object_calls
        ] == [
            "seen",
            "seen",
        ]
        assert (
            env.record_manager.recorded_episodes[0]["meta_dict"]["instruction"]
            == "instruction-template-7-actor-7"
        )

    def test_evaluate_uses_task_instruction_context_for_rendering(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        env = _StubStepEnv(episodes=[[_StepState()]])
        orchard_env = _StubOrchardEnv(env=env, success_steps=[1])

        class _ContextTask:
            roles: ClassVar[dict[str, Any]] = {
                "pick": RoleSpec(description="the object to pick up"),
            }

            def __init__(self) -> None:
                self.instruction = _StubInstruction(
                    actor_description_mode="seen"
                )
                self.context_calls: list[dict[str, Any]] = []

            def get_role_candidates(
                self, role_id: str, *, swap: bool = False
            ) -> list[TargetRef]:
                del role_id, swap
                return [TargetRef("actor_a")]

            def get_operable_scene_names(self) -> list[str]:
                return ["actor_a", "actor_b"]

            def build_validator(
                self,
                context: Any = None,
            ) -> _StubValidator:
                del context
                return _StubValidator(success_step=1)

            def build_instruction_context(
                self,
                env: Any,
                *,
                actor_description_seed: int,
                context: Any = None,
            ) -> dict[str, Any]:
                del context
                self.context_calls.append(
                    {
                        "env": env,
                        "actor_description_seed": actor_description_seed,
                    }
                )
                return {
                    "actor1": SimpleNamespace(name="pick-actor"),
                    "actor2": SimpleNamespace(name="place-actor"),
                }

        context_task = _ContextTask()
        orchard_env.task = context_task
        self.patch_runtime(monkeypatch, tasks=[orchard_env])
        env.record_manager = _StubRecordManager()

        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
            seed=7,
        )()
        policy = _ObservationCapturingPolicy()

        evaluator.evaluate(policy)

        assert policy.observations_seen[0]["instruction"] == (
            "instruction-template-7-actor-7"
        )
        assert context_task.context_calls == [
            {
                "env": env,
                "actor_description_seed": 7,
            }
        ]
        assert context_task.instruction.render_calls == [
            {
                "actors": {
                    "actor1": SimpleNamespace(name="pick-actor"),
                    "actor2": SimpleNamespace(name="place-actor"),
                },
                "template_seed": 7,
                "actor_description_seed": 7,
            }
        ]
        assert (
            env.record_manager.recorded_episodes[0]["meta_dict"]["instruction"]
            == "instruction-template-7-actor-7"
        )

    def test_evaluator_init_systemexits_on_snapshot_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        import robo_orchard_sim.asset_manager.snapshot as snap_mod
        from robo_orchard_sim.asset_manager.snapshot.errors import (
            InvalidSnapshotYamlError,
        )
        from robo_orchard_sim.pipeline.evaluator import (
            evaluator as evaluator_module,
        )

        snap_path = tmp_path / "bad_snap.yaml"
        snap_path.write_text("placeholder", encoding="utf-8")

        def _raise_snapshot_error(path, registry, *, strict=True):
            raise InvalidSnapshotYamlError("bad yaml")

        monkeypatch.setattr(
            evaluator_module,
            "_create_asset_registry",
            lambda asset_root: f"registry:{asset_root}",
        )
        monkeypatch.setattr(snap_mod, "load_snapshot", _raise_snapshot_error)

        cfg = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
            snapshot_path=snap_path,
        )

        with pytest.raises(SystemExit, match="snapshot"):
            cfg()

    def test_evaluator_init_systemexits_on_splits_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        import robo_orchard_sim.asset_manager.splits as splits_mod
        from robo_orchard_sim.asset_manager.splits.errors import (
            InvalidSplitsYamlError,
        )
        from robo_orchard_sim.pipeline.evaluator import (
            evaluator as evaluator_module,
        )

        splits_path = tmp_path / "bad_splits.yaml"
        splits_path.write_text("placeholder", encoding="utf-8")

        def _raise_splits_error(path, registry, *, strict=True):
            raise InvalidSplitsYamlError("bad yaml")

        monkeypatch.setattr(
            evaluator_module,
            "_create_asset_registry",
            lambda asset_root: f"registry:{asset_root}",
        )
        monkeypatch.setattr(
            splits_mod, "load_asset_splits", _raise_splits_error
        )

        cfg = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
            splits_path=splits_path,
        )

        with pytest.raises(SystemExit, match="splits"):
            cfg()

    def test_evaluator_init_loads_splits_when_path_given(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        import robo_orchard_sim.asset_manager.splits as splits_mod
        from robo_orchard_sim.pipeline.evaluator import (
            evaluator as evaluator_module,
        )

        sentinel = object()
        splits_path = tmp_path / "splits.yaml"
        splits_path.write_text("placeholder", encoding="utf-8")
        monkeypatch.setattr(
            evaluator_module,
            "_create_asset_registry",
            lambda asset_root: f"registry:{asset_root}",
        )
        monkeypatch.setattr(
            splits_mod,
            "load_asset_splits",
            lambda path, registry, **kw: sentinel,
        )

        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
            splits_path=splits_path,
        )()

        assert evaluator._splits is sentinel

    def test_evaluator_passes_splits_to_resolver(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        import robo_orchard_sim.asset_manager.splits as splits_mod

        sentinel = object()
        env = _StubStepEnv(episodes=[[_StepState()]])
        orchard_env = _StubOrchardEnv(env=env, success_steps=[1])
        registry = self.patch_runtime(monkeypatch, tasks=[orchard_env])
        monkeypatch.setattr(
            splits_mod,
            "load_asset_splits",
            lambda path, registry, **kw: sentinel,
        )
        splits_path = tmp_path / "splits.yaml"
        splits_path.write_text("placeholder", encoding="utf-8")

        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
            splits_path=splits_path,
        )()
        evaluator.evaluate(_StubPolicy())

        assert evaluator._splits is sentinel
        assert registry.build_kwargs[0]["resolver"].splits is sentinel

    def test_episode_records_distinct_meta_dicts_for_multi_env(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        env = _StubStepEnv(episodes=[[_StepState()]], num_envs=2)
        orchard_env = _StubOrchardEnv(env=env, success_steps=[1])
        self.patch_runtime(monkeypatch, tasks=[orchard_env])
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            episode_num=1,
            max_steps=1,
            seed=7,
        )()
        env.record_manager = _StubRecordManager()

        evaluator.evaluate(_StubPolicy())

        assert env.record_manager.recorded_episodes == [
            {
                "meta_dict": [
                    {
                        "init_position": {
                            "actor_a": [0.0, 0.1, 0.2, 1.0, 0.0, 0.0, 0.0],
                            "actor_b": [1.0, 1.1, 1.2, 1.0, 0.0, 0.0, 0.0],
                        },
                        "final_position": {
                            "actor_a": [0.3, 0.4, 0.5, 1.0, 0.0, 0.0, 0.0],
                            "actor_b": [1.3, 1.4, 1.5, 1.0, 0.0, 0.0, 0.0],
                        },
                        "actors": {
                            "actor_a": {
                                "actor_category": "apple",
                                "actor_type": "fruit",
                                "actor_uuid": "uuid-apple",
                                "bbox": None,
                            },
                            "actor_b": {
                                "actor_category": "basket",
                                "actor_type": "container",
                                "actor_uuid": "uuid-basket",
                                "bbox": None,
                            },
                        },
                        "task_success": 1.0,
                        "task_progress": 1.0,
                    },
                    {
                        "init_position": {
                            "actor_a": [1.0, 1.1, 1.2, 1.0, 0.0, 0.0, 0.0],
                            "actor_b": [2.0, 2.1, 2.2, 1.0, 0.0, 0.0, 0.0],
                        },
                        "final_position": {
                            "actor_a": [1.3, 1.4, 1.5, 1.0, 0.0, 0.0, 0.0],
                            "actor_b": [2.3, 2.4, 2.5, 1.0, 0.0, 0.0, 0.0],
                        },
                        "actors": {
                            "actor_a": {
                                "actor_category": "apple",
                                "actor_type": "fruit",
                                "actor_uuid": "uuid-apple",
                                "bbox": None,
                            },
                            "actor_b": {
                                "actor_category": "basket",
                                "actor_type": "container",
                                "actor_uuid": "uuid-basket",
                                "bbox": None,
                            },
                        },
                        "task_success": 1.0,
                        "task_progress": 1.0,
                    },
                ]
            }
        ]

    def _patch_build_task(
        self,
        monkeypatch: pytest.MonkeyPatch,
        build_task,
    ) -> None:
        from robo_orchard_sim.pipeline.evaluator import (
            evaluator as evaluator_module,
        )

        self.patch_runtime(monkeypatch, tasks=[])
        monkeypatch.setattr(
            evaluator_module, "_get_task_builder", lambda: build_task
        )

    @staticmethod
    def _asset_resolution_error():
        from robo_orchard_sim.asset_manager.resolver.asset_resolver import (
            AssetResolutionError,
        )

        return AssetResolutionError(
            role="distractors",
            filter_repr="{}",
            cause=ValueError("only 0 asset(s) match"),
        )

    def test_evaluate_unresolvable_seed_excluded_from_results(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls = {"n": 0}

        def build_task(task_name, *, resolver=None, config_path=None):
            del task_name, resolver, config_path
            i = calls["n"]
            calls["n"] += 1
            if i == 0:
                raise self._asset_resolution_error()
            return _StubOrchardEnv(
                env=_StubStepEnv(episodes=[[_StepState()]]),
                success_steps=[1],
            )

        self._patch_build_task(monkeypatch, build_task)
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            seed=100,
            episode_num=2,
            max_steps=1,
            resample_on_skip=False,
        )()

        result = evaluator.evaluate(_StubPolicy())

        assert [e.seed for e in result.episode_results] == [101]

    def test_evaluate_unresolvable_seed_recorded_in_skipped_episodes(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls = {"n": 0}

        def build_task(task_name, *, resolver=None, config_path=None):
            del task_name, resolver, config_path
            i = calls["n"]
            calls["n"] += 1
            if i == 0:
                raise self._asset_resolution_error()
            return _StubOrchardEnv(
                env=_StubStepEnv(episodes=[[_StepState()]]),
                success_steps=[1],
            )

        self._patch_build_task(monkeypatch, build_task)
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            seed=100,
            episode_num=2,
            max_steps=1,
            resample_on_skip=False,
        )()

        result = evaluator.evaluate(_StubPolicy())

        assert [s.seed for s in result.skipped_episodes] == [100]
        assert "0 asset(s) match" in result.skipped_episodes[0].reason

    def test_evaluate_non_resolution_error_recorded_as_failed_episode(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls = {"n": 0}

        def build_task(task_name, *, resolver=None, config_path=None):
            del task_name, resolver, config_path
            i = calls["n"]
            calls["n"] += 1
            if i == 0:
                raise RuntimeError("boom")
            return _StubOrchardEnv(
                env=_StubStepEnv(episodes=[[_StepState()]]),
                success_steps=[1],
            )

        self._patch_build_task(monkeypatch, build_task)
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            seed=100,
            episode_num=2,
            max_steps=1,
            resample_on_skip=False,
        )()

        result = evaluator.evaluate(_StubPolicy())

        assert result.skipped_episodes == []
        assert any(
            e.seed == 100 and e.stop_reason.startswith("episode_error")
            for e in result.episode_results
        )

    def test_evaluate_resamples_skipped_seed_to_reach_episode_num(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls = {"n": 0}

        def build_task(task_name, *, resolver=None, config_path=None):
            del task_name, resolver, config_path
            i = calls["n"]
            calls["n"] += 1
            if i == 0:
                raise self._asset_resolution_error()
            return _StubOrchardEnv(
                env=_StubStepEnv(episodes=[[_StepState()]]),
                success_steps=[1],
            )

        self._patch_build_task(monkeypatch, build_task)
        evaluator = EvaluatorCfg(
            task_name="place_a2b",
            asset_root="/tmp/assets",
            seed=100,
            episode_num=2,
            max_steps=1,
            resample_on_skip=True,
        )()

        result = evaluator.evaluate(_StubPolicy())

        assert len(result.episode_results) == 2
        assert [s.seed for s in result.skipped_episodes] == [100]

    def test_evaluate_resample_uses_explicit_scene_seed_candidates(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from robo_orchard_sim.asset_manager.resolver.asset_resolver import (
            AssetResolutionError,
        )

        calls = {"n": 0}

        def build_task(task_name, *, resolver=None, config_path=None):
            del task_name, resolver, config_path
            i = calls["n"]
            calls["n"] += 1
            if i == 0:
                raise AssetResolutionError(
                    role="distractors",
                    filter_repr="{}",
                    cause=ValueError("only 0 asset(s) match"),
                )
            return _StubOrchardEnv(
                env=_StubStepEnv(episodes=[[_StepState()]]),
                success_steps=[1],
            )

        self._patch_build_task(monkeypatch, build_task)
        evaluator = EvaluatorCfg(
            task_name="place_a2b_easy",
            asset_root="/tmp/assets",
            seed=100,
            episode_num=2,
            max_steps=1,
            resample_on_skip=True,
            scene_seed_candidates=(100, 200, 201, 202, 203, 204),
        )()

        result = evaluator.evaluate(_StubPolicy())

        assert [episode.seed for episode in result.episode_results] == [
            200,
            201,
        ]
        assert result.attempted_scene_seeds == [100, 200, 201]


@pytest.mark.parametrize("episode_count", [1, 2, 3])
def test_evaluate_swap_scene_build_error_records_all_assigned_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    episode_count: int,
) -> None:
    from robo_orchard_sim import benchmark

    def fail_scene(*args, **kwargs):
        raise RuntimeError("scene construction failed")

    monkeypatch.setattr(benchmark, "build_task", fail_scene)
    with EvaluatorCfg(
        task_name="place_a2b_hard",
        asset_root=str(tmp_path),
        seed=100,
        episode_num=episode_count,
        swap=SwapConfig(enabled=True, swap_per_scene=2),
    )() as evaluator:
        result = evaluator.run_with_runtime(_StubPolicy(), sim_app=object())

    assert [
        (episode.seed, episode.success, episode.stop_reason)
        for episode in result.episode_results
    ] == [
        (100 + index // 2, False, "episode_error:RuntimeError")
        for index in range(episode_count)
    ]


@pytest.mark.parametrize("skip_first", [False, True])
def test_evaluate_fixed_seeds_successful_scenes_keep_partial_final_quota(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    skip_first: bool,
) -> None:
    from robo_orchard_sim import benchmark
    from robo_orchard_sim.asset_manager.resolver.asset_resolver import (
        AssetResolutionError,
    )

    scene_seeds = iter((17, 3, 91))

    def build_task(*args, **kwargs):
        seed = next(scene_seeds)
        if skip_first and seed == 17:
            raise AssetResolutionError("target", "{}", ValueError("no asset"))
        return _StubOrchardEnv(
            env=_StubStepEnv(episodes=[[_StepState()] for _ in range(4)]),
            success_steps=[1] * 4,
        )

    engine = types.ModuleType("robo_orchard_sim.ext.envs.env_base")
    engine.IsaacEnvContextManager = _StubEnvContextManager
    monkeypatch.setitem(sys.modules, engine.__name__, engine)
    monkeypatch.setattr(benchmark, "build_task", build_task)
    with EvaluatorCfg(
        task_name="pick_category",
        asset_root=str(tmp_path),
        episode_num=9,
        max_steps=1,
        swap=SwapConfig(enabled=True, swap_per_scene=4),
        scene_seed_candidates=(17, 3, 91),
        resample_on_skip=False,
    )() as evaluator:
        result = evaluator.run_with_runtime(_StubPolicy(), sim_app=object())

    assert [(ep.seed, ep.success) for ep in result.episode_results] == (
        ([] if skip_first else [(17, True)] * 4)
        + [(3, True)] * 4
        + [(91, True)]
    )
