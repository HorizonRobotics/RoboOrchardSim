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

"""Evaluator implementation with explicit per-step episode loop."""

from __future__ import annotations
import os
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Generator

import numpy as np
import torch
import yaml
from pydantic import Field, StrictBool, model_validator
from robo_orchard_core.envs.env_base import EnvStepReturn
from robo_orchard_core.policy.base import PolicyConfig, PolicyMixin
from robo_orchard_core.utils.config import (
    ClassConfig,
    ClassType_co,
    Config,
)

from robo_orchard_sim.contracts.joint_command import UnifiedJointCommand
from robo_orchard_sim.contracts.policy_binding import (
    CanonicalPolicyInput,
    PolicyRequirement,
)
from robo_orchard_sim.orchard_env.camera_mode import CameraMode
from robo_orchard_sim.orchard_env.task_templates.composite_task import (
    CompositeStep,
    CompositeTask,
)
from robo_orchard_sim.pipeline.evaluator.base import (
    RESAMPLE_ATTEMPT_MULTIPLIER,
    EpisodeResult,
    EvaluationResult,
    InstructionMode,
    SkippedEpisode,
    adjudicate_negative_frame,
    resolve_effective_rounds,
    resolve_instruction_mode,
    validate_subtask_config,
)
from robo_orchard_sim.policy.canonicalizer import (
    canonicalize_observations,
    validate_policy_compatibility,
)
from robo_orchard_sim.policy.chunk_lifecycle import (
    ChunkedPolicy,
    PendingActionsPolicy,
)
from robo_orchard_sim.task_components.role_registry import (
    RoleRegistry,
    TargetRef,
)
from robo_orchard_sim.task_components.selector import (
    SelectorName,
    create_selector,
)
from robo_orchard_sim.task_components.validators.base import (
    Validator,
    ValidatorOutput,
)
from robo_orchard_sim.task_components.validators.context import (
    ValidatorContext,
)

if TYPE_CHECKING:
    from robo_orchard_sim.asset_manager.splits import AssetSplits
    from robo_orchard_sim.ext.envs.env_base import IsaacEnvContextManager
    from robo_orchard_sim.ext.envs.manager_based_env import (
        IsaacManagerBasedEnv,
    )
    from robo_orchard_sim.launcher import SimpleIsaacAppLauncher
    from robo_orchard_sim.orchard_env.orchard_env import OrchardEnv
    from robo_orchard_sim.task_components.validators import negative_validator

__all__ = [
    "Evaluator",
    "EvaluatorCfg",
    "EvaluationRuntime",
    "LaunchConfig",
    "evaluation_runtime",
]


class _UnsupportedSubtaskQueueError(ValueError):
    """The task or validator cannot execute a multi-round evaluation."""


@dataclass
class _EpisodeMonitor:
    validator: negative_validator.NegativeValidator
    applicable: tuple[bool, ...]


def _log_negative_events(report: dict[str, Any]) -> None:
    failed = report["triggered"]
    events = report["violations"] if failed else report["diagnostics"]
    if not events:
        return
    first = events[0]
    prefix = (
        "[negative_validation] episode={episode} action_step={action_step}"
    ).format(**first)
    if first["subtask_index"] is not None:
        prefix += " subtask={subtask_index}".format(**first)

    def describe(event: dict[str, Any]) -> str:
        label = "reason" if failed else "candidate"
        fields = ["{}={}".format(label, event["reason"])]
        for key in ("source", "allowed", "actual"):
            if event.get(key) is not None:
                fields.append(f"{key}={event[key]}")
        return " ".join(fields)

    result = "failed" if failed else "diagnostic"
    details = "; ".join(describe(event) for event in events)
    cause = (
        "stop_reason=negative_violation"
        if failed
        else "suppressed_by=same_step_success"
    )
    print(f"{prefix} result={result} {details} {cause}")


def _new_subtask_records(
    queue: list[dict[str, TargetRef]],
    validator: Validator | None,
    *,
    subtask_max_steps: list[int | None] | None = None,
) -> list[dict[str, Any]]:
    """Initialize round records without activating future validators."""
    criteria = (
        dict.fromkeys(validator.criteria_name, False) if validator else {}
    )
    stages = (
        {
            validator.criteria_name[index]: 0.0
            for index in validator.progress_criteria
        }
        if validator
        else {}
    )
    records = [
        {
            "index": index + 1,
            "targets": {
                role_id: asdict(target) for role_id, target in bindings.items()
            },
            "instruction": None,
            "start_step": None,
            "end_step": None,
            "success": False,
            "progress": 0.0,
            "metrics": {"criteria_reached": dict(criteria)},
            "stage_scores": dict(stages),
            "checker_summary": None,
        }
        for index, bindings in enumerate(queue)
    ]
    if subtask_max_steps is not None:
        for record, max_step in zip(records, subtask_max_steps, strict=True):
            record["max_step"] = max_step
    return records


def _activate_subtask_record(record: dict, validator: Validator) -> None:
    record["metrics"] = {
        "criteria_reached": dict.fromkeys(validator.criteria_name, False)
    }
    record["stage_scores"] = {
        validator.criteria_name[index]: 0.0
        for index in validator.progress_criteria
    }


def _aggregate_subtasks(
    records: list[dict[str, Any]],
    *,
    criteria_by_subtask: list[tuple[str, ...]] | None = None,
) -> ValidatorOutput:
    """Combine equally weighted rounds into the existing result format."""
    num_rounds = len(records)
    ordered_progress = 0.0
    for record in records:
        ordered_progress += record["progress"]
        if not record["success"]:
            break
    criteria_reached = {}
    stage_scores = {}
    for index, record in enumerate(records):
        prefix = "subtask_{}".format(record["index"])
        if criteria_by_subtask is not None:
            criteria_reached.update(
                (f"{prefix}/{name}", False)
                for name in criteria_by_subtask[index]
            )
        for name, reached in record["metrics"]["criteria_reached"].items():
            criteria_reached[f"{prefix}/{name}"] = bool(reached)
        for name, score in record["stage_scores"].items():
            stage_scores[f"{prefix}/{name}"] = score / num_rounds
    output = ValidatorOutput(
        success=all(record["success"] for record in records),
        progress=sum(record["progress"] for record in records) / num_rounds,
        metrics={
            "subtasks": deepcopy(records),
            "criteria_reached": criteria_reached,
            "task_progress_ordered": ordered_progress / num_rounds,
        },
        stage_scores=stage_scores,
    )
    reports = [
        record["metrics"]["negative_validation"]
        for record in records
        if "negative_validation" in record["metrics"]
    ]
    if reports:
        last = reports[-1]
        output.failed = last["triggered"]
        output.failure_reason = last["failure_reason"]
        output.metrics["negative_validation"] = deepcopy(
            {
                **last,
                "diagnostics": [
                    event
                    for report in reports
                    for event in report["diagnostics"]
                ],
            }
        )
    return output


def _get_task_builder():
    from robo_orchard_sim.benchmark import build_task

    return build_task


def _get_asset_resolution_error_cls():
    from robo_orchard_sim.asset_manager.resolver.asset_resolver import (
        AssetResolutionError,
    )

    return AssetResolutionError


def _create_asset_registry(asset_root: str):
    from robo_orchard_sim.asset_manager.registry import AssetRegistry

    return AssetRegistry(asset_root)


def _create_asset_resolver(
    *,
    registry_obj: Any,
    seed: int,
    active_snapshot: frozenset[str] | None = None,
    splits: "AssetSplits | None" = None,
):
    """Create the resolver used to assemble one episode-scoped task.

    The resolver is seeded from the episode seed supplied by the evaluator.
    That means asset identity selection can vary from episode to episode,
    while the same seed is also forwarded to ``env.reset(...)`` for
    reset-time randomness such as pose variation.
    """
    from robo_orchard_sim.asset_manager.resolver import AssetResolver

    return AssetResolver(
        registry=registry_obj,
        splits=splits,
        rng=np.random.default_rng(seed),
        active_snapshot=active_snapshot,
    )


def _get_isaac_env_context_manager_cls():
    from robo_orchard_sim.ext.envs.env_base import IsaacEnvContextManager

    return IsaacEnvContextManager


def _create_launcher(**kwargs: Any):
    from robo_orchard_sim.launcher import SimpleIsaacAppLauncher

    return SimpleIsaacAppLauncher(**kwargs)


def _close_launcher(launcher: "SimpleIsaacAppLauncher") -> None:
    close = getattr(launcher, "close", None)
    if callable(close):
        close()
        return

    destructor = getattr(launcher, "__del__", None)
    if callable(destructor):
        destructor()


class LaunchConfig(Config):
    """Launcher options for evaluator-owned Isaac app startup."""

    headless: bool = True
    enable_cameras: bool = True
    virtual_display: bool = False


@dataclass(frozen=True)
class EvaluationRuntime:
    """Externally owned runtime objects for policy evaluation."""

    sim_app: Any


@contextmanager
def evaluation_runtime(
    launch: LaunchConfig | None = None,
) -> Generator[EvaluationRuntime, None, None]:
    """Own one Isaac app for the whole ``with`` block.

    The app is closed only on block exit. IsaacSim 5.1 shutdown may hard-exit
    the process (stage-transition deadlock plus the launcher watchdog), so any
    result that must survive has to be written inside the block.
    """
    launch = launch or LaunchConfig()
    launcher = _create_launcher(
        headless=launch.headless,
        enable_cameras=launch.enable_cameras,
        virtual_display=launch.virtual_display,
    )
    try:
        yield EvaluationRuntime(sim_app=launcher.app)
    finally:
        _close_launcher(launcher)


class Evaluator:
    """Evaluator that runs fixed-number episodes with explicit step loops."""

    InitFromConfig: bool = True

    cfg: "EvaluatorCfg"

    def __init__(self, cfg: "EvaluatorCfg") -> None:
        self.cfg = cfg
        self._launcher: SimpleIsaacAppLauncher | None = None
        self._runtime: EvaluationRuntime | None = None
        self._env_cm: IsaacEnvContextManager | None = None
        self._env: IsaacManagerBasedEnv | None = None
        self._task: OrchardEnv | None = None
        self._record_run_dir: str | None = None
        self._recording_enabled = self.cfg.enable_recording
        self._recording_started = False
        # Built once for role-based tasks and rebound each episode, so
        # that anything holding a reference follows the current target.
        self._role_registry: Any = None
        self._active_step: CompositeStep | None = None
        self._active_snapshot_uuids: frozenset[str] | None = None
        self._splits: AssetSplits | None = None
        self._asset_registry = _create_asset_registry(self.cfg.asset_root)
        if (
            self.cfg.snapshot_path is not None
            or self.cfg.splits_path is not None
        ):
            _reg = self._asset_registry
            if self.cfg.snapshot_path is not None:
                from robo_orchard_sim.asset_manager.snapshot import (
                    SnapshotError,
                    load_snapshot,
                )

                try:
                    self._active_snapshot_uuids = load_snapshot(
                        self.cfg.snapshot_path, _reg
                    ).uuids
                except SnapshotError as exc:
                    raise SystemExit(
                        "\nERROR loading snapshot "
                        f"{self.cfg.snapshot_path}: {exc}"
                    ) from exc
            if self.cfg.splits_path is not None:
                from robo_orchard_sim.asset_manager.splits import (
                    AssetSplitsError,
                    load_asset_splits,
                )

                try:
                    self._splits = load_asset_splits(
                        self.cfg.splits_path, _reg
                    )
                except AssetSplitsError as exc:
                    raise SystemExit(
                        f"\nERROR loading splits {self.cfg.splits_path}: {exc}"
                    ) from exc
        if self.cfg.enable_recording:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            self._record_run_dir = os.path.join(
                self.cfg.record_dir,
                f"{self.cfg.task_name}_{timestamp}",
            )

    def __enter__(self) -> "Evaluator":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        del exc_type, exc_val, exc_tb
        self.close()

    def close(self) -> None:
        self._close_env()
        if self._launcher is None:
            return

        _close_launcher(self._launcher)
        self._launcher = None

    def evaluate(
        self,
        policy_or_cfg: PolicyMixin | PolicyConfig,
    ) -> EvaluationResult:
        """Run evaluation episodes for one policy instance.

        Args:
            policy_or_cfg (PolicyMixin | PolicyConfig):
                A ready policy instance or a policy config that can build one.

        Returns:
            EvaluationResult: Aggregated episode evaluation statistics.
        """
        policy = self._normalize_policy(policy_or_cfg)
        if self.cfg.camera_mode == "rgb_only":
            requirement = self._get_policy_requirement(policy)
            if (
                requirement is not None
                and "depth" in requirement.required_camera_modalities
            ):
                raise ValueError(
                    "camera_mode=rgb_only is incompatible with a policy "
                    "that requires depth."
                )
        self._ensure_launcher()
        resolution_error_cls = _get_asset_resolution_error_cls()

        # Reusing a scene only serves swap; without it every episode
        # gets a scene of its own, as evaluation has always run.
        per_scene = (
            max(1, self.cfg.swap.swap_per_scene)
            if self.cfg.swap.enabled
            else 1
        )
        # A scene that fails to resolve costs an attempt either way; with
        # resampling off the attempt budget is just the episode count, so
        # a skipped scene means that many fewer episodes get run.
        scenes_needed = -(-self.cfg.episode_num // per_scene)
        max_attempts = scenes_needed * (
            RESAMPLE_ATTEMPT_MULTIPLIER if self.cfg.resample_on_skip else 1
        )
        if self.cfg.scene_seed_candidates is None:
            scene_seed_candidates = tuple(
                range(self.cfg.seed, self.cfg.seed + max_attempts)
            )
        else:
            scene_seed_candidates = tuple(self.cfg.scene_seed_candidates)
            if len(scene_seed_candidates) < max_attempts:
                raise ValueError(
                    "scene_seed_candidates must provide at least "
                    f"{max_attempts} seeds, got {len(scene_seed_candidates)}"
                )
            if len(set(scene_seed_candidates)) != len(scene_seed_candidates):
                raise ValueError("scene_seed_candidates must be unique")
            scene_seed_candidates = scene_seed_candidates[:max_attempts]
        episode_results: list[EpisodeResult] = []
        skipped_episodes: list[SkippedEpisode] = []
        attempted_scene_seeds: list[int] = []
        fixed_schedule = (
            self.cfg.scene_seed_candidates is not None
            and not self.cfg.resample_on_skip
        )
        scene_idx = 0
        while (
            len(episode_results) < self.cfg.episode_num
            and scene_idx < max_attempts
        ):
            # Scene layer: objects are drawn once here and stay put for
            # every episode below.
            scene_seed = scene_seed_candidates[scene_idx]
            # A fixed list reserves each scene's original episode quota,
            # including a partial final scene even after earlier skips.
            scene_episodes = min(
                per_scene,
                self.cfg.episode_num
                - (
                    scene_idx * per_scene
                    if fixed_schedule
                    else len(episode_results)
                ),
            )
            attempted_scene_seeds.append(scene_seed)
            scene_idx += 1
            self._recording_enabled = self._should_record_episode(
                len(episode_results)
            )
            try:
                env = self._open_scene(
                    scene_idx=scene_idx - 1,
                    scene_seed=scene_seed,
                )
            except resolution_error_cls as exc:
                print(
                    f"[skip scene seed={scene_seed}] "
                    f"asset resolution failed: {exc}"
                )
                self._close_env()
                skipped_episodes.append(
                    SkippedEpisode(seed=scene_seed, reason=str(exc))
                )
                continue
            except Exception as exc:
                # A usable seed whose scene cannot be built fails every
                # episode assigned to that scene, including swap episodes.
                print(
                    f"Scene seed={scene_seed} failed to build with "
                    f"{type(exc).__name__}: {exc}"
                )
                self._close_env()
                for _ in range(scene_episodes):
                    episode_results.append(
                        self._build_episode_error_result(
                            episode_idx=len(episode_results),
                            seed=scene_seed,
                            exc=exc,
                        )
                    )
                continue

            for episode_in_scene in range(scene_episodes):
                if len(episode_results) >= self.cfg.episode_num:
                    break
                global_idx = len(episode_results)
                self._recording_enabled = self._should_record_episode(
                    global_idx
                )
                self._recording_started = False
                # Under swap the whole point is that the instruction is
                # the only thing that changed, so the episodes of one
                # scene reset from the same seed and the objects land
                # where they landed before. Without it, each episode is
                # meant to be a fresh arrangement.
                episode_seed = (
                    scene_seed
                    if self.cfg.swap.enabled
                    else scene_seed + episode_in_scene
                )
                try:
                    result = self._run_episode(
                        env=env,
                        policy=policy,
                        seed=episode_seed,
                        episode_idx=episode_in_scene,
                        global_episode_idx=global_idx,
                    )
                except _UnsupportedSubtaskQueueError:
                    self._close_env()
                    raise
                except Exception as exc:
                    print(
                        f"Episode {global_idx + 1}/"
                        f"{self.cfg.episode_num} failed with "
                        f"{type(exc).__name__}: {exc}"
                    )
                    result = self._build_episode_error_result(
                        episode_idx=global_idx,
                        seed=episode_seed,
                        exc=exc,
                    )
                if self._recording_started:
                    result.metrics = {
                        **result.metrics,
                        "record_dir": os.path.join(
                            self._scene_record_dir(
                                scene_idx=scene_idx - 1, seed=scene_seed
                            ),
                            f"episode_{global_idx:04d}_seed_{episode_seed}",
                        ),
                    }
                episode_results.append(result)

            self._close_env()

        success_count = sum(1 for x in episode_results if x.success)
        average_progress = (
            sum(x.progress for x in episode_results) / len(episode_results)
            if episode_results
            else 0.0
        )
        success_rate = (
            success_count / len(episode_results) if episode_results else 0.0
        )
        return EvaluationResult(
            episode_num=self.cfg.episode_num,
            seed_start=self.cfg.seed,
            success_rate=success_rate,
            average_progress=average_progress,
            episode_results=episode_results,
            skipped_episodes=skipped_episodes,
            attempted_scene_seeds=attempted_scene_seeds,
        )

    def _build_episode_error_result(
        self,
        *,
        episode_idx: int,
        seed: int,
        exc: Exception,
    ) -> EpisodeResult:
        """Build a complete failed episode result for per-seed errors."""
        error_type = type(exc).__name__
        return EpisodeResult(
            seed=seed,
            success=False,
            progress=0.0,
            steps=0,
            stop_reason=f"episode_error:{error_type}",
            metrics={},
        )

    def create_launcher(self) -> SimpleIsaacAppLauncher:
        """Create the Isaac application launcher for this evaluator."""
        return _create_launcher(
            headless=self.cfg.launch.headless,
            enable_cameras=self.cfg.launch.enable_cameras,
            virtual_display=self.cfg.launch.virtual_display,
        )

    def run_with_runtime(
        self,
        policy_or_cfg: PolicyMixin | PolicyConfig,
        runtime: EvaluationRuntime | None = None,
        *,
        sim_app: Any | None = None,
    ) -> EvaluationResult:
        """Evaluate using an externally owned Isaac runtime."""
        if runtime is None:
            if sim_app is None:
                raise ValueError(
                    "sim_app is required when runtime is not provided"
                )
            runtime = EvaluationRuntime(sim_app=sim_app)

        previous_runtime = self._runtime
        self._runtime = runtime
        try:
            return self.evaluate(policy_or_cfg)
        finally:
            self.close()
            self._runtime = previous_runtime

    def _ensure_launcher(self) -> SimpleIsaacAppLauncher | Any:
        if self._runtime is not None:
            return self._runtime.sim_app
        if self._launcher is not None:
            return self._launcher

        self._launcher = self.create_launcher()
        return self._launcher

    def _ensure_env(self) -> IsaacManagerBasedEnv:
        if self._env is not None:
            return self._env
        return self._open_env()

    def _build_task_from_cfg(self, *, seed: int) -> OrchardEnv:
        """Build one orchard task using the provided episode seed."""
        config_path = self.cfg.task_config_path
        if config_path is not None:
            config_path = os.path.abspath(config_path)
            if not os.path.isfile(config_path):
                raise FileNotFoundError(
                    f"task_config_path does not exist: {config_path}"
                )

        resolver = _create_asset_resolver(
            registry_obj=self._asset_registry,
            seed=seed,
            active_snapshot=self._active_snapshot_uuids,
            splits=self._splits,
        )
        task_builder = _get_task_builder()
        task = task_builder(
            self.cfg.task_name,
            resolver=resolver,
            config_path=config_path,
        )
        return task

    def _open_env(
        self,
        task: OrchardEnv | None = None,
        *,
        seed: int | None = None,
    ) -> IsaacManagerBasedEnv:
        self._ensure_launcher()

        if task is None:
            if seed is None:
                seed = self.cfg.seed
            task = self._build_task_from_cfg(seed=seed)
        self._task = task

        task.configure_camera_mode(self.cfg.camera_mode)
        env_cfg = task.to_isaac_env_cfg()
        env_context_manager_cls = _get_isaac_env_context_manager_cls()
        self._env_cm = env_context_manager_cls(
            env_cfg,
            with_new_stage=True,
            disable_exit_on_stop=True,
        )
        self._env = self._env_cm.__enter__()
        return self._env

    def _close_env(self) -> None:
        if self._env_cm is None:
            self._task = None
            self._env = None
            return

        self._env_cm.__exit__(None, None, None)
        self._env_cm = None
        self._env = None
        self._task = None

    def _reload_env(
        self,
        task: OrchardEnv | None = None,
        *,
        seed: int | None = None,
    ) -> IsaacManagerBasedEnv:
        self._close_env()
        return self._open_env(task=task, seed=seed)

    def _scene_record_dir(self, *, scene_idx: int, seed: int) -> str:
        if self._record_run_dir is None:
            raise RuntimeError("Recording directory requested when disabled.")
        return os.path.join(
            self._record_run_dir,
            f"scene_{scene_idx:04d}_seed_{seed}",
        )

    def _should_record_episode(self, episode_idx: int) -> bool:
        limit = self.cfg.num_record
        return self.cfg.enable_recording and (
            limit is None or episode_idx < limit
        )

    def _open_scene(
        self,
        *,
        scene_idx: int,
        scene_seed: int,
    ) -> IsaacManagerBasedEnv:
        """Build one scene, to be reused by all of its episodes.

        Objects are drawn here and stay put until the scene is closed;
        each episode below only rebinds roles and resets poses.
        """
        task = self._build_task_from_cfg(seed=scene_seed)
        if self._recording_enabled:
            from robo_orchard_sim.ext.envs.managers.record import (
                ManualRecordControllerCfg,
            )

            task = task.configure_recording(
                file_path=self._scene_record_dir(
                    scene_idx=scene_idx,
                    seed=scene_seed,
                ),
                controller=ManualRecordControllerCfg(),
            )
        # A registry belongs to the scene it was built for: its bindings
        # name scene entities that disappear when the scene does.
        self._role_registry = None
        return self._reload_env(task=task)

    def _get_runtime_task(self) -> Any:
        """Return the task bound to the current evaluator environment."""
        if self._task is None:
            self._ensure_env()
        assert self._task is not None
        task = self._task.task
        if isinstance(task, CompositeTask):
            return (self._active_step or task.steps[0]).task
        return task

    def _get_composite_task(self) -> CompositeTask | None:
        if self._task is not None and isinstance(
            self._task.task, CompositeTask
        ):
            return self._task.task
        return None

    def _bind_roles_for_episode(self, episode_idx: int, seed: int) -> None:
        """Point each declared role at its target for this episode.

        The registry outlives the episode: only its bindings change, so
        whoever holds a reference to it follows along without being
        rebuilt.
        """
        task = self._get_runtime_task()

        if self._role_registry is None:
            self._role_registry = RoleRegistry(num_envs=1)

        for role_id, role_spec in task.roles.items():
            candidates = task.get_role_candidates(
                role_id, swap=self.cfg.swap.enabled
            )
            if role_spec.cardinality == "one":
                if not candidates:
                    raise ValueError(f"Role {role_id!r} has no candidates")
                chosen = candidates[0]
                if self.cfg.swap.enabled:
                    selector = create_selector(
                        self.cfg.swap.selector, seed=seed, role_id=role_id
                    )
                    chosen = selector.select(candidates, 1, episode_idx)[0]
                self._role_registry.bind_one(0, role_id, chosen)
            else:
                self._role_registry.bind_many(0, role_id, list(candidates))

    def _bind_subtask_roles(self, bindings: dict[str, TargetRef]) -> None:
        """Rebind queue targets without changing the task or scene."""
        if (
            self._role_registry is None
            or self._get_composite_task() is not None
        ):
            self._role_registry = RoleRegistry(num_envs=1)
        for role_id, target in bindings.items():
            self._role_registry.bind_one(0, role_id, target)

    def _build_validator_context(self) -> ValidatorContext:
        """Build the runtime context the validator and instruction share."""
        if self._task is None:
            self._ensure_env()
        assert self._task is not None

        # Episodes always bind before this runs; the fallback registry
        # only serves callers that build a context outside that loop.
        role_registry = self._role_registry or RoleRegistry(num_envs=1)
        return ValidatorContext.from_embodiment(
            self._task.embodiment, role_registry
        )

    def _normalize_policy(
        self,
        policy_or_cfg: PolicyMixin | PolicyConfig,
    ) -> PolicyMixin:
        if isinstance(policy_or_cfg, PolicyMixin):
            return policy_or_cfg
        return policy_or_cfg()

    def _resolve_policy_tag(self, policy: PolicyMixin) -> str | None:
        """Return unified logging tag from policy or policy cfg."""
        logging_tag = getattr(policy, "logging_tag", None)
        if isinstance(logging_tag, str):
            return logging_tag
        cfg = getattr(policy, "cfg", None)
        cfg_logging_tag = getattr(cfg, "logging_tag", None)
        if isinstance(cfg_logging_tag, str):
            return cfg_logging_tag
        return None

    def _extract_done_flag(self, done: bool | torch.Tensor | None) -> bool:
        if done is None:
            return False
        if isinstance(done, torch.Tensor):
            return bool(done.any().item())
        return done

    def _extract_terminated(self, step_return: EnvStepReturn) -> bool:
        return self._extract_done_flag(step_return.terminated)

    def _extract_truncated(self, step_return: EnvStepReturn) -> bool:
        return self._extract_done_flag(step_return.truncated)

    def _settle_scene(self, env: IsaacManagerBasedEnv) -> EnvStepReturn:
        from robo_orchard_sim.utils.env_utils import SettleTracker

        max_settle_steps = max(self.cfg.max_settle_steps, 1)
        tracker = SettleTracker(streak=self.cfg.settle_streak)
        latest_step_return = env.step()
        for _ in range(max_settle_steps):
            if tracker.update(env.scene):
                return latest_step_return
            latest_step_return = env.step()
        for name, rot_deg, pos_mm in tracker.last_breaches:
            print(
                f"[Scene asset not settled]: name={name}, "
                f"rot_offset={rot_deg:.3f}deg, pos_offset={pos_mm:.3f}mm",
            )
        return latest_step_return

    def _start_manual_recording(
        self,
        env: IsaacManagerBasedEnv,
        *,
        prefix: str | None = None,
    ) -> None:
        if not self._recording_enabled:
            return

        record_manager = env.record_manager
        if record_manager is None:
            return

        # One scene's episodes share a writer root, so each episode needs
        # its own prefix to land in a directory of its own.
        self._recording_started = record_manager.start_record(
            prefix=prefix or ""
        )

    def _build_episode_metadata(
        self,
        env: IsaacManagerBasedEnv,
        context: ValidatorContext,
        scene_names: list[str],
        validator_output: ValidatorOutput,
        instruction_text: str | None,
        *,
        env_idx: int = 0,
    ) -> dict[str, Any]:
        # TODO：user can add meata data here

        if not scene_names:
            return {}

        from robo_orchard_sim.utils.env_utils import bbox_of

        def _pose(state: Any) -> list[float]:
            # Recorded poses stay 7-dim (pos + quat); the captured state
            # carries velocities beyond that.
            return state[:7].cpu().numpy().tolist()

        meta_data = {
            "init_position": {
                name: _pose(context.init_state_of(name, env_idx))
                for name in scene_names
            },
            "final_position": {
                name: _pose(context.final_state_of(name, env_idx))
                for name in scene_names
            },
            "actors": {
                name: {
                    "actor_category": env.scene[name].cfg.category
                    or "unknown",
                    "actor_type": env.scene[name].cfg.actor_type or "unknown",
                    "actor_uuid": env.scene[name].cfg.uuid or "unknown",
                    "bbox": bbox_of(env.scene[name].cfg),
                }
                for name in scene_names
            },
            "task_success": float(validator_output.success),
            "task_progress": float(validator_output.progress),
        }
        if "subtasks" in validator_output.metrics:
            meta_data["task_progress_ordered"] = validator_output.metrics[
                "task_progress_ordered"
            ]
            meta_data["subtasks"] = [
                {
                    "index": record["index"],
                    "instruction": record["instruction"],
                    "start_step": record["start_step"],
                    "end_step": record["end_step"],
                    "success": record["success"],
                    "progress": record["progress"],
                }
                for record in validator_output.metrics["subtasks"]
            ]
            for metadata, record in zip(
                meta_data["subtasks"],
                validator_output.metrics["subtasks"],
                strict=True,
            ):
                if "max_step" in record:
                    metadata["max_step"] = record["max_step"]
        if instruction_text is not None:
            meta_data["instruction"] = instruction_text

        if "negative_validation" in validator_output.metrics:
            meta_data["negative_validation"] = validator_output.metrics[
                "negative_validation"
            ]
        return meta_data

    def _build_policy_instruction(
        self,
        env: IsaacManagerBasedEnv,
        *,
        template_seed: int,
        actor_description_seed: int,
        context: ValidatorContext | None = None,
    ) -> str | None:
        composite = self._get_composite_task()
        if composite is not None:
            assert self._active_step is not None
            return (
                composite.params.full_instruction
                if self.cfg.instruction_mode == "full"
                else self._active_step.instruction
            )
        task = self._get_runtime_task()
        if task.instruction is None:
            return None

        instruction = task.instruction
        actors = task.build_instruction_context(
            env,
            actor_description_seed=actor_description_seed,
            context=context,
        )
        return instruction.render(
            actors=actors,
            template_seed=template_seed,
            actor_description_seed=actor_description_seed,
        )

    def _record_episode_metadata(
        self,
        env: IsaacManagerBasedEnv,
        context: ValidatorContext,
        scene_names: list[str],
        validator_output: ValidatorOutput,
        instruction_text: str | None,
    ) -> None:
        if not self._recording_started and (
            self.cfg.enable_recording or self.cfg.num_record is not None
        ):
            return
        record_manager = getattr(env, "record_manager", None)
        if record_manager is None:
            return

        num_envs = getattr(env, "num_envs", 1)
        meta_dict: dict[str, Any] | list[dict[str, Any]]
        if num_envs > 1:
            meta_dict = [
                self._build_episode_metadata(
                    env,
                    context,
                    scene_names,
                    validator_output,
                    instruction_text,
                    env_idx=env_idx,
                )
                for env_idx in range(num_envs)
            ]
        else:
            meta_dict = self._build_episode_metadata(
                env,
                context,
                scene_names,
                validator_output,
                instruction_text,
            )

        if not meta_dict:
            return

        record_manager.set_episode_user_data({"meta_dict": meta_dict})
        record_manager.record_pre_reset()

    def _prepare_episode(
        self,
        env: IsaacManagerBasedEnv,
        policy: PolicyMixin,
        seed: int,
        *,
        episode_idx: int = 0,
        template_seed: int | None = None,
        actor_description_seed: int | None = None,
        subtask_bindings: dict[str, TargetRef] | None = None,
    ) -> tuple[
        dict[str, Any],
        list[str],
        Validator,
        str | None,
        ValidatorContext,
    ]:
        # Bind this episode's targets before the reset, so the terms
        # that place objects, the validator and the instruction all
        # describe the same ones.
        if subtask_bindings is None:
            self._bind_roles_for_episode(episode_idx, seed)
        else:
            self._bind_subtask_roles(subtask_bindings)
        reset_return = env.reset(
            seed=seed,
            role_bindings=(
                self._role_registry.bindings(0)
                if self._role_registry is not None
                else None
            ),
        )
        observations = reset_return.observations

        settle_return = self._settle_scene(env)
        observations = settle_return.observations

        # Tasks own operable identities; the context owns settled state.
        composite = self._get_composite_task()
        operable_names = (
            list(
                dict.fromkeys(
                    name
                    for step in composite.steps
                    for name in step.task.get_operable_scene_names()
                )
            )
            if composite is not None
            else self._get_runtime_task().get_operable_scene_names()
        )
        if template_seed is None:
            template_seed = seed
        if actor_description_seed is None:
            actor_description_seed = seed
        validator, instruction_text, context = self._prepare_subtask(
            env=env,
            policy=policy,
            operable_names=operable_names,
            template_seed=template_seed,
            actor_description_seed=actor_description_seed,
        )
        return (
            observations,
            operable_names,
            validator,
            instruction_text,
            context,
        )

    def _prepare_subtask(
        self,
        *,
        env: IsaacManagerBasedEnv,
        policy: PolicyMixin,
        operable_names: list[str],
        template_seed: int,
        actor_description_seed: int,
        reset_policy: bool = True,
    ) -> tuple[Validator, str | None, ValidatorContext]:
        """Build fresh round state without resetting or settling the scene."""
        context = self._build_validator_context()
        if self._get_composite_task() is not None:
            operable_names = (
                self._get_runtime_task().get_operable_scene_names()
            )
        if operable_names:
            context.capture_init_states(env, operable_names)
        instruction_text = self._build_policy_instruction(
            env=env,
            template_seed=template_seed,
            actor_description_seed=actor_description_seed,
            context=context,
        )
        if instruction_text is not None:
            print(f"instruction: {instruction_text}")
        validator = self._get_runtime_task().build_validator(context=context)
        validator.reset()
        if isinstance(validator, Validator):
            validator.prepare(env)
        if reset_policy:
            policy.reset()
        return validator, instruction_text, context

    def _prepare_episode_monitor(
        self,
        env: IsaacManagerBasedEnv,
        subtask_queue: list[dict[str, TargetRef]] | None,
        context: ValidatorContext,
    ) -> _EpisodeMonitor | None:
        """Resolve the selected queue once, after the reset has bound roles."""
        if not self.cfg.negative_validation:
            return None
        from robo_orchard_sim.task_components.validators import negative_scope

        assert self._task is not None
        composite = self._get_composite_task()
        if composite is not None:
            assert subtask_queue is not None
            steps = [
                (step.task, bindings)
                for step, bindings in zip(
                    composite.steps, subtask_queue, strict=True
                )
            ]
        else:
            if subtask_queue is None:
                assert self._role_registry is not None
                subtask_queue = [
                    {
                        role: (tuple(ref) if isinstance(ref, list) else ref)
                        for role, ref in self._role_registry.bindings(
                            0
                        ).items()
                        if isinstance(ref, TargetRef)
                        or (
                            isinstance(ref, list)
                            and ref
                            and all(
                                isinstance(item, TargetRef) for item in ref
                            )
                        )
                    }
                ]
            steps = [
                (self._get_runtime_task(), bindings)
                for bindings in subtask_queue
            ]
        scene = negative_scope.NegativeScopeScene.from_scene(
            self._task.scene,
            registry=self._asset_registry,
            runtime_scene=env.scene,
        )
        scope = negative_scope.build_negative_scope(
            scene=scene, steps=steps, standalone=composite is None
        )
        if scope is None:
            return None
        from robo_orchard_sim.task_components.validators import (
            negative_validator,
        )

        monitor = negative_validator.NegativeValidator(scope, steps)
        monitor.prepare(env, context)
        return _EpisodeMonitor(
            monitor,
            tuple(permission is not None for permission in scope.permissions),
        )

    def _step_episode(
        self,
        env: IsaacManagerBasedEnv,
        policy: PolicyMixin,
        observations: dict[str, Any],
        validator: Validator,
        instruction_text: str | None,
        *,
        subtask_queue: list[dict[str, TargetRef]] | None = None,
        operable_names: list[str] | None = None,
        template_seed: int = 0,
        actor_description_seed: int = 0,
        episode_number: int = 1,
        monitoring: _EpisodeMonitor | None = None,
    ) -> tuple[int, str, ValidatorOutput, bool]:
        stop_reason = "max_steps"
        steps = 0
        composite = self._get_composite_task()
        full_instruction_mode = (
            composite is not None and self.cfg.instruction_mode == "full"
        )
        fixed_horizon = validator.fixed_horizon
        if subtask_queue is not None and fixed_horizon:
            raise _UnsupportedSubtaskQueueError(
                "num_rounds > 1 does not support fixed_horizon validators"
            )
        records = (
            _new_subtask_records(
                subtask_queue,
                None if composite is not None else validator,
                subtask_max_steps=self.cfg.subtask_max_steps,
            )
            if subtask_queue is not None
            else None
        )
        criteria_by_subtask = (
            [step.task.evaluation_criteria_names for step in composite.steps]
            if composite is not None
            else None
        )
        active_idx = 0
        pending_actions = None
        if records is not None:
            if composite is not None:
                _activate_subtask_record(records[0], validator)
            records[0]["instruction"] = instruction_text
            records[0]["start_step"] = 1
            pending_actions = getattr(policy, "has_pending_actions", None)
            if pending_actions is not None and not callable(pending_actions):
                raise TypeError("has_pending_actions must be callable")
        policy_tag = self._resolve_policy_tag(policy)
        validator_output = ValidatorOutput(
            success=False,
            progress=0.0,
            metrics={},
        )
        positive_output = validator_output
        record_manager = (
            env.record_manager if self._recording_started else None
        )
        for step_idx in range(self.cfg.max_steps):
            policy_input = self._build_policy_input(
                policy=policy,
                observations=observations,
                instruction_text=instruction_text,
            )
            action = policy(policy_input)
            if isinstance(action, UnifiedJointCommand):
                if self._task is None:
                    raise RuntimeError(
                        "Task runtime is required to translate "
                        "UnifiedJointCommand actions."
                    )
                embodiment = self._task.embodiment
                action = embodiment.translate_joint_command_to_env_action(
                    action
                )
            if record_manager is None:
                recording_step = None
                step_return = env.step(action)
            else:
                recording_step = env.step_count
                step_return = env.step(action, record=False)
            observations = step_return.observations
            steps = step_idx + 1
            reached_step_limit = steps >= self.cfg.max_steps
            terminated = not fixed_horizon and self._extract_terminated(
                step_return
            )
            truncated = not fixed_horizon and self._extract_truncated(
                step_return
            )
            record = records[active_idx] if records is not None else None
            subtask_exhausted = (
                record is not None
                and record.get("max_step") is not None
                and steps - record["start_step"] + 1 >= record["max_step"]
            )
            draining = record is not None and record["success"]
            monitor = (
                monitoring.validator
                if monitoring is not None and monitoring.applicable[active_idx]
                else None
            )
            frame_report = None
            if monitor is not None:
                positive, events = monitor.evaluate(
                    env, validator, action_step=steps
                )
                if not draining:
                    positive_output = positive
                    validator_output = adjudicate_negative_frame(
                        positive,
                        events,
                        episode=episode_number,
                        action_step=steps,
                        subtask_index=record["index"]
                        if record is not None
                        else None,
                        step_id=composite.steps[active_idx].id
                        if composite is not None
                        else None,
                    )
                    if validator_output.failed:
                        validator_output = monitor.confirm_failure(
                            validator_output, events[0]["reason"]
                        )
                    if events:
                        frame_report = validator_output.metrics[
                            "negative_validation"
                        ]
                        _log_negative_events(frame_report)
            elif not draining:
                validator_output = validator.evaluate(env, env_idx=0)
                positive_output = validator_output
            violation = frame_report is not None and frame_report["triggered"]
            if not draining:
                if record is not None and (
                    validator_output.success
                    or violation
                    or terminated
                    or truncated
                    or reached_step_limit
                    or subtask_exhausted
                ):
                    record["success"] = validator_output.success
                    record["progress"] = (
                        1.0
                        if validator_output.success
                        else validator_output.progress
                    )
                    record["metrics"] = deepcopy(validator_output.metrics)
                    if violation:
                        record["failed"] = True
                        record["failure_reason"] = (
                            validator_output.failure_reason
                        )
                    record["stage_scores"] = deepcopy(
                        validator_output.stage_scores
                    )
                    record["checker_summary"] = (
                        validator.metric_store.checker_summary()
                        if validator.metric_store is not None
                        else None
                    )
            if record is not None and not (monitor is not None and draining):
                record["end_step"] = steps
            if step_idx % 50 == 0:
                tag = "" if policy_tag is None else f"[{policy_tag}] "
                print(
                    f"{tag}[step={step_idx}] "
                    f"validator_output={positive_output}"
                )

            completed = validator_output.success
            has_next = records is not None and active_idx + 1 < len(records)
            if violation:
                stop_reason = "negative_violation"
            elif records is None and validator_output.failed:
                validator_output = replace(validator_output, success=False)
                stop_reason = "validator_failure"
            elif not fixed_horizon:
                if completed and not has_next:
                    stop_reason = (
                        "success"
                        if records is None
                        or all(record["success"] for record in records)
                        else "subtasks_completed"
                    )
                elif terminated:
                    stop_reason = "terminated"
                elif truncated:
                    stop_reason = "truncated"
                elif (
                    not reached_step_limit
                    and subtask_exhausted
                    and not has_next
                ):
                    stop_reason = "subtask_max_steps"

            final = reached_step_limit or stop_reason != "max_steps"
            if final:
                if fixed_horizon and stop_reason == "max_steps":
                    validator_output = validator.finalize()
                if records is not None:
                    validator_output = _aggregate_subtasks(
                        records, criteria_by_subtask=criteria_by_subtask
                    )

            frame_accepted = True
            if record_manager is not None:
                task_progress = float(validator_output.progress)
                if records is not None and not final:
                    task_progress = (
                        sum(
                            record["progress"]
                            for record in records[:active_idx]
                        )
                        + (1.0 if completed else task_progress)
                    ) / len(records)
                step_data: dict[str, Any] = {
                    "instruction": instruction_text or "",
                    "task_progress": task_progress,
                }
                if frame_report is not None:
                    step_data["negative_validation"] = (
                        validator_output.metrics["negative_validation"]
                    )
                record_manager.update_step_user_data({"data": step_data})
                frame_accepted = record_manager.record_step(
                    observations, step_count=recording_step, final=final
                )

            if final:
                return steps, stop_reason, validator_output, not frame_accepted

            if not fixed_horizon and (completed or subtask_exhausted):
                if (
                    not full_instruction_mode
                    and not subtask_exhausted
                    and pending_actions is not None
                    and pending_actions()
                ):
                    continue
                assert records is not None
                assert subtask_queue is not None
                assert operable_names is not None
                active_idx += 1
                if composite is not None:
                    self._active_step = composite.steps[active_idx]
                    if (
                        full_instruction_mode
                        and not completed
                        and subtask_exhausted
                        and isinstance(policy, ChunkedPolicy)
                    ):
                        policy.clear_pending_actions()
                self._bind_subtask_roles(subtask_queue[active_idx])
                validator, instruction_text, _ = self._prepare_subtask(
                    env=env,
                    policy=policy,
                    operable_names=operable_names,
                    template_seed=template_seed,
                    actor_description_seed=actor_description_seed,
                    reset_policy=not full_instruction_mode,
                )
                if monitoring is not None:
                    monitoring.validator.activate(active_idx, env, validator)
                if validator.fixed_horizon:
                    raise _UnsupportedSubtaskQueueError(
                        "Composite/queue does not support "
                        "fixed_horizon validators"
                    )
                if composite is not None:
                    _activate_subtask_record(records[active_idx], validator)
                records[active_idx]["start_step"] = steps + 1
                records[active_idx]["instruction"] = instruction_text
                validator_output = ValidatorOutput(False, 0.0, {})

        if fixed_horizon:
            validator_output = validator.finalize()

        if records is not None:
            validator_output = _aggregate_subtasks(
                records, criteria_by_subtask=criteria_by_subtask
            )
        return steps, stop_reason, validator_output, False

    def _build_policy_input(
        self,
        *,
        policy: PolicyMixin,
        observations: dict[str, Any],
        instruction_text: str | None,
    ) -> Any:
        assert self._task is not None
        canonical = canonicalize_observations(
            observations=observations,
            instruction=instruction_text,
            schema=self._task.get_policy_binding_schema(),
            timestamp_s=(
                self._env.step_count * self._env.step_dt
                if self._env is not None
                else None
            ),
            control_dt_s=(
                self._env.step_dt if self._env is not None else None
            ),
        )
        self._validate_policy_input(policy=policy, canonical=canonical)
        return canonical

    @staticmethod
    def _get_policy_requirement(
        policy: PolicyMixin,
    ) -> PolicyRequirement | None:
        policy_requirement = getattr(policy, "policy_requirement", None)
        return policy_requirement() if callable(policy_requirement) else None

    @staticmethod
    def _validate_policy_input(
        *,
        policy: PolicyMixin,
        canonical: CanonicalPolicyInput,
    ) -> None:
        requirement = Evaluator._get_policy_requirement(policy)
        if requirement is None:
            return

        validate_policy_compatibility(
            canonical=canonical,
            requirement=requirement,
        )

    def _run_episode(
        self,
        env: IsaacManagerBasedEnv,
        policy: PolicyMixin,
        seed: int,
        *,
        episode_idx: int = 0,
        global_episode_idx: int = 0,
        template_seed: int | None = None,
        actor_description_seed: int | None = None,
    ) -> EpisodeResult:
        subtask_queue = None
        composite = self._get_composite_task()
        if composite is not None:
            if len(composite.steps) != self.cfg.num_rounds:
                raise _UnsupportedSubtaskQueueError(
                    "num_rounds differs from composite queue"
                )
            self._active_step = composite.steps[0]
            subtask_queue = [
                dict(step.role_bindings) for step in composite.steps
            ]
            if (
                self.cfg.instruction_mode == "full"
                and self.cfg.subtask_max_steps is not None
                and any(
                    budget is not None for budget in self.cfg.subtask_max_steps
                )
                and isinstance(policy, PendingActionsPolicy)
                and not isinstance(policy, ChunkedPolicy)
            ):
                raise _UnsupportedSubtaskQueueError(
                    "full mode with local budgets requires "
                    "clear_pending_actions"
                )
        elif self.cfg.num_rounds > 1:
            try:
                subtask_queue = self._get_runtime_task().build_subtask_queue(
                    seed, self.cfg.num_rounds
                )
            except NotImplementedError as exc:
                raise _UnsupportedSubtaskQueueError(str(exc)) from exc
        if template_seed is None:
            template_seed = seed
        if actor_description_seed is None:
            actor_description_seed = seed
        (
            observations,
            operable_names,
            validator,
            instruction_text,
            context,
        ) = self._prepare_episode(
            env=env,
            policy=policy,
            seed=seed,
            episode_idx=episode_idx,
            template_seed=template_seed,
            actor_description_seed=actor_description_seed,
            subtask_bindings=(
                subtask_queue[0] if subtask_queue is not None else None
            ),
        )
        monitoring = self._prepare_episode_monitor(env, subtask_queue, context)
        if monitoring is not None:
            monitoring.validator.activate(0, env, validator)
        if composite is not None:
            context = self._build_validator_context()
            context.capture_init_states(env, operable_names)
        self._start_manual_recording(
            env, prefix=f"episode_{global_episode_idx:04d}_seed_{seed}"
        )
        (
            steps,
            stop_reason,
            validator_output,
            terminal_frame_dropped,
        ) = self._step_episode(
            env=env,
            policy=policy,
            observations=observations,
            validator=validator,
            instruction_text=instruction_text,
            subtask_queue=subtask_queue,
            operable_names=operable_names,
            template_seed=template_seed,
            actor_description_seed=actor_description_seed,
            episode_number=global_episode_idx + 1,
            monitoring=monitoring,
        )

        replay_instruction = instruction_text
        if composite is not None and self.cfg.instruction_mode == "subtask":
            replay_instruction = "\n".join(
                f"subtask_{record['index']}: {record['instruction']}"
                for record in validator_output.metrics["subtasks"]
                if record["end_step"] is not None and record["instruction"]
            )
        if operable_names:
            context.capture_final_states(env, operable_names)
        self._record_episode_metadata(
            env,
            context,
            operable_names,
            validator_output,
            replay_instruction,
        )

        if subtask_queue is not None:
            checker_summary = {
                "subtask_{}".format(record["index"]): deepcopy(
                    record["checker_summary"]
                )
                for record in validator_output.metrics["subtasks"]
            }
        else:
            checker_summary = (
                validator.metric_store.checker_summary()
                if validator.metric_store is not None
                else None
            )
        metrics = validator_output.metrics
        report = metrics.get("negative_validation")
        if report is not None and not report["triggered"]:
            print(
                f"[negative_validation] episode={global_episode_idx + 1} "
                "enabled=true triggered=false"
            )
        if terminal_frame_dropped:
            metrics = {**metrics, "recording_error": "terminal_frame_dropped"}
        return EpisodeResult(
            seed=seed,
            success=validator_output.success,
            progress=validator_output.progress,
            steps=steps,
            stop_reason=stop_reason,
            metrics=metrics,
            instruction=replay_instruction or "",
            stage_scores=dict(validator_output.stage_scores),
            checker_summary=checker_summary,
        )


class SwapConfig(Config):
    """Rotate a task's target between episodes of one scene.

    Off by default: a scene then serves a single episode and every role
    stays on the target it was built with, which is how evaluation has
    always behaved.

    Turning it on selects targets using ``selector``. By default each
    scene serves one episode, with a new seed for each scene. Setting
    ``swap_per_scene`` above one reuses a scene for multiple episodes.
    Within a scene, random visits each candidate once
    per shuffled round; round-robin follows declaration order. Those
    episodes also reset from the same seed, so the objects stay where
    they were and the instruction is the only thing that changed —
    which is what makes the score read as instruction-following rather
    than as luck with the arrangement. Tasks whose target has no
    alternatives — a single declared object, no clutter to draw from —
    are unaffected: their candidate pool holds one entry and every
    episode picks it.
    """

    enabled: bool = False
    swap_per_scene: int = 1
    """Episodes one scene serves. Only read when swap is enabled."""
    selector: SelectorName = "random"


class EvaluatorCfg(ClassConfig):
    class_type: ClassType_co[Evaluator] = Evaluator
    task_name: str
    asset_root: str
    task_config_path: str | None = None
    instruction_mode: InstructionMode | None = None
    camera_mode: CameraMode = "native"
    enable_recording: bool = False
    num_record: int | None = None
    """Record only the first N episodes; None records every episode."""
    record_dir: str = "logs/records"
    launch: LaunchConfig = LaunchConfig()
    seed: int = 0
    episode_num: int = 1
    num_rounds: int = Field(default=1, strict=True)
    swap: SwapConfig = SwapConfig()
    resample_on_skip: bool = True
    scene_seed_candidates: tuple[int, ...] | None = None
    max_steps: int = 1000
    negative_validation: StrictBool = False
    subtask_max_steps: (
        list[Annotated[int, Field(strict=True)] | None] | None
    ) = Field(default=None, strict=True)
    """Optional per-round action limits; None entries use only max_steps."""
    max_settle_steps: int = 250
    settle_streak: int = 50
    snapshot_path: Path | None = None
    splits_path: Path | None = None

    def save_evaluation_settings(self, config_dir: Path) -> None:
        """Save the effective runtime options beside the task YAML copy."""
        settings = {
            "task_name": self.task_name,
            "task_config_path": self.task_config_path,
        }
        if self.instruction_mode is not None:
            settings["instruction_mode"] = self.instruction_mode
        if self.camera_mode != "native":
            settings["camera_mode"] = self.camera_mode
        if self.negative_validation:
            settings["negative_validation"] = True
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "evaluation_settings.yaml").write_text(
            yaml.safe_dump(settings, sort_keys=False), encoding="utf-8"
        )

    @model_validator(mode="before")
    @classmethod
    def resolve_round_count(cls, data):
        """Distinguish omitted rounds from an explicit, inconsistent one."""
        if isinstance(data, dict):
            data = dict(data)
            data["num_rounds"] = resolve_effective_rounds(
                task_name=data.get("task_name"),
                task_config_path=data.get("task_config_path"),
                supplied="num_rounds" in data,
                num_rounds=data.get("num_rounds"),
            )
        return data

    @model_validator(mode="after")
    def _validate_subtask_mode(self) -> EvaluatorCfg:
        self.instruction_mode = resolve_instruction_mode(
            task_name=self.task_name, instruction_mode=self.instruction_mode
        )
        validate_subtask_config(
            num_rounds=self.num_rounds,
            subtask_max_steps=self.subtask_max_steps,
            swap_enabled=self.swap.enabled,
            allow_single_subtask_budget=self.task_name == "composite",
        )
        return self
