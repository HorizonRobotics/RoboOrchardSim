# Project RoboOrchard
#
# Copyright (c) 2024 Horizon Robotics. All Rights Reserved.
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

"""Place-a2b task definition built on ``TaskBase``."""

from __future__ import annotations
import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import Field
from robo_orchard_core.envs.managers.events import EventManagerCfg
from robo_orchard_core.utils.config import Config

from robo_orchard_sim.asset_manager.metadata import get_joint
from robo_orchard_sim.ext.cfg_wrappers.managers.scene_entity_cfg import (
    SceneEntityCfg,
)
from robo_orchard_sim.ext.envs.managers.events.light_reset import (
    LightResetTermCfg,
)
from robo_orchard_sim.ext.envs.managers.events.pose_reset import (
    PoseResetTermCfg,
)
from robo_orchard_sim.ext.envs.managers.events.texture_reset import (
    TextureResetTermCfg,
)
from robo_orchard_sim.orchard_env.assets import (
    ArticulatedObjectSpec,
    ObjectSpec,
    RigidObjectSpec,
)
from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets
from robo_orchard_sim.orchard_env.task_spec import RoleSpec
from robo_orchard_sim.orchard_env.task_templates.task_base import TaskBase
from robo_orchard_sim.orchard_env.task_templates.task_events import (
    build_camera_reset_terms,
)
from robo_orchard_sim.orchard_env.task_templates.task_params import (
    TaskCameraResetConfig,
    TaskLightResetConfig,
    TaskPoseResetConfig,
    TaskTextureResetConfig,
)
from robo_orchard_sim.task_components.instructions.base import (
    InstructionActor,
    InstructionWrapper,
    LiteralInstruction,
)
from robo_orchard_sim.task_components.instructions.counterfactual import (
    CounterfactualCondition,
    counterfactual_condition_for_task,
    counterfactual_instruction_actors,
)
from robo_orchard_sim.task_components.logic_mode import (
    LogicPlacePairSelector,
    LogicStageSelector,
    PlaceA2BLogicEpisode,
    resolve_place_a2b_episode,
)
from robo_orchard_sim.task_components.role_registry import TargetRef
from robo_orchard_sim.task_components.selector import create_selector
from robo_orchard_sim.task_components.validators.base import (
    Validator,
)
from robo_orchard_sim.task_components.validators.checkers import (
    PlacementGeometryChecker,
    StationaryChecker,
)
from robo_orchard_sim.task_components.validators.context import (
    ValidatorContext,
)
from robo_orchard_sim.task_components.validators.counterfactual import (
    CounterfactualSpec,
    CounterfactualStageRelationSelector,
    CounterfactualStageSelector,
    CounterfactualStageSpec,
    CounterfactualStageTracker,
    CounterfactualValidator,
)
from robo_orchard_sim.task_components.validators.metrics import (
    AnyRoleMetricSelector,
    MetricStore,
)
from robo_orchard_sim.task_components.validators.physical_entity import (
    SceneEntityKey,
    has_articulation_components,
    placement_body_keys,
    resolve_bound_placement_bodies,
)
from robo_orchard_sim.task_components.validators.pnp_rubric import (
    DEFAULT_REACH_DWELL_STEPS,
    PICK_ROLE,
    PLACE_ROLE,
    PNP_STAGES,
    RigidPnPRubric,
)
from robo_orchard_sim.task_components.validators.role_scope import RoleScope

if TYPE_CHECKING:
    from robo_orchard_sim.ext.models.assets.asset_cfg import GroupAssetCfg


class PlaceA2BTaskParams(Config):
    """Task-level parameters for place-a2b."""

    pose_reset: TaskPoseResetConfig = TaskPoseResetConfig()
    light_reset: TaskLightResetConfig | None = None
    texture_reset: TaskTextureResetConfig | None = None
    camera_reset: TaskCameraResetConfig | None = None
    reach_dwell_steps: int = DEFAULT_REACH_DWELL_STEPS
    placement_height_tolerance: float = Field(
        default=0.02, ge=0, allow_inf_nan=False
    )
    placement_dwell_steps: int = Field(default=15, ge=1)
    logic_mode: Literal["or", "not"] | None = None
    logic_role: Literal["pick", "place"] = "pick"


_SWAP_POOLS: dict[str, tuple[str, ...]] = {
    PICK_ROLE: (PICK_ROLE, "distractors_pick"),
    PLACE_ROLE: (PLACE_ROLE, "distractors_place"),
}
"""Asset groups each role may draw from under swap.

The clutter around the pick object was sampled to resemble it, and the
same holds for the place target, so each role rotates within its own
group and never into the other's — one is grasped, the other receives.
"""


class PlaceA2BTask(TaskBase):
    """A generic place-a2b task with one pick object and one place object."""

    evaluation_criteria_names: ClassVar[tuple[str, ...]] = PNP_STAGES
    roles: ClassVar[dict[str, RoleSpec]] = {
        PICK_ROLE: RoleSpec(
            description="the object to pick up",
            cardinality="one",
            required_traits=("is_graspable",),
        ),
        PLACE_ROLE: RoleSpec(
            description="where the picked object should end up",
            cardinality="one",
        ),
    }

    def __init__(
        self,
        assets: TaskAssets,
        params: PlaceA2BTaskParams | None = None,
        instruction: InstructionWrapper | None = None,
        role_bindings: Mapping[str, TargetRef] | None = None,
        *,
        scene_owned_assets: bool = False,
    ):
        self.params = params or PlaceA2BTaskParams()
        super().__init__(assets, instruction=instruction)

        self._scene_owned_assets = scene_owned_assets
        self._explicit_bindings: dict[str, TargetRef] | None = None
        if role_bindings is not None:
            if set(role_bindings) != set(self.roles) or any(
                not isinstance(target, TargetRef)
                for target in role_bindings.values()
            ):
                raise ValueError(
                    "Place-a2b requires single pick and place TargetRefs"
                )
            reordered = dict(self.assets.role_candidates)
            for role_id, target in role_bindings.items():
                matches = [
                    spec
                    for spec in self.assets.by_role(role_id)
                    if spec.scene_name == target.scene_name
                ]
                if len(matches) != 1:
                    raise ValueError(
                        f"Target outside role {role_id}: {target}"
                    )
                spec = matches[0]
                if target.operation is not None:
                    raise ValueError(
                        f"Place-a2b targets have no operation: {target}"
                    )
                if role_id == PICK_ROLE or isinstance(spec, RigidObjectSpec):
                    if (
                        not isinstance(spec, RigidObjectSpec)
                        or target.semantic_name is not None
                        or target.operation is not None
                        or target.placement_region is not None
                    ):
                        raise ValueError(
                            f"Expected a whole rigid object: {target}"
                        )
                else:
                    if not isinstance(spec, ArticulatedObjectSpec):
                        raise ValueError(
                            "Place requires a rigid or articulated object: "
                            f"{target}"
                        )
                    try:
                        placement_body_keys(spec, target)
                    except KeyError as error:
                        raise ValueError(
                            f"Invalid place target {target}: {error}"
                        ) from error
                reordered[role_id] = [
                    spec,
                    *(
                        candidate
                        for candidate in self.assets.by_role(role_id)
                        if candidate.scene_name != target.scene_name
                    ),
                ]
            self.assets = TaskAssets(role_candidates=reordered)
            self._explicit_bindings = dict(role_bindings)

        self.pick_object = self.assets.by_role(PICK_ROLE)[0]
        self.place_object = self.assets.by_role(PLACE_ROLE)[0]
        self._logic_episode: PlaceA2BLogicEpisode | None = None
        if self.params.logic_mode is not None:
            if isinstance(self.place_object, ArticulatedObjectSpec):
                raise ValueError(
                    "PlaceA2BTask logic_mode currently only "
                    "supports rigid containers."
                )
            if (
                self.instruction is not None
                and self.instruction.template == "place_a2b_default"
            ):
                self.instruction = InstructionWrapper(
                    f"place_a2b_{self.params.logic_role}_{self.params.logic_mode}",
                    template_mode=self.instruction.template_mode,
                    actor_description_mode=self.instruction.actor_description_mode,
                )

        self.distractors: list[ObjectSpec] = [
            spec
            for role_id, specs in self.assets.role_candidates.items()
            if role_id not in self.roles
            for spec in specs
        ]

    def _role_candidate_specs(
        self, role_id: str, *, include_clutter: bool
    ) -> list[ObjectSpec]:
        """Return candidate specs for a role, including split NOT groups."""
        if not include_clutter:
            return list(self.assets.by_role(role_id))
        clutter_prefix = (
            "distractors_pick"
            if role_id == PICK_ROLE
            else "distractors_place"
            if role_id == PLACE_ROLE
            else None
        )
        if clutter_prefix is None:
            return list(self.assets.by_role(role_id))
        return [
            *self.assets.by_role(role_id),
            *(
                spec
                for group, specs in self.assets.role_candidates.items()
                if group.startswith(clutter_prefix)
                for spec in specs
            ),
        ]

    def get_role_candidates(
        self,
        role_id: str,
        *,
        swap: bool = False,
    ) -> list[TargetRef]:
        """Offer the objects this role may point at.

        Under swap each role also rotates through the clutter drawn to
        resemble it, but never through the other role's: one object is
        grasped, the other receives it. A YAML that declares no matching
        clutter yields a single candidate and nothing rotates.
        """
        if (
            self._explicit_bindings is not None
            and role_id in self._explicit_bindings
        ):
            return [self._explicit_bindings[role_id]]
        return [
            TargetRef(spec.scene_name)
            for spec in self._role_candidate_specs(
                role_id, include_clutter=swap
            )
        ]

    def get_role_scene_entities(
        self, role_id: str, *, swap: bool = False
    ) -> list[SceneEntityKey]:
        """Expose eligible receiver regions with separate bounds."""
        if role_id != PLACE_ROLE:
            return super().get_role_scene_entities(role_id, swap=swap)
        specs = self.assets.flatten()
        entities = []
        for target in self.get_role_candidates(role_id, swap=swap):
            spec = specs[target.scene_name]
            if isinstance(spec, ArticulatedObjectSpec):
                entities.extend(placement_body_keys(spec, target))
            else:
                entities.append(target.scene_name)
        return entities

    @staticmethod
    def resolve_place_entities(
        env: Any, target: TargetRef
    ) -> tuple[SceneEntityKey, ...]:
        """Resolve eligible live regions or a whole rigid receiver."""
        asset = env.scene[target.scene_name]
        try:
            regions = asset.cfg.placement_regions
        except AttributeError:
            regions = ()
        if (
            regions
            or has_articulation_components(asset)
            or target.semantic_name is not None
            or target.placement_region is not None
        ):
            return resolve_bound_placement_bodies(env, target)
        return (target.scene_name,)

    def build_subtask_queue(
        self, seed: int, num_rounds: int
    ) -> list[dict[str, TargetRef]]:
        """Select round targets from existing pick and place candidates."""
        if type(num_rounds) is not int or num_rounds < 1:
            raise ValueError("num_rounds must be a positive integer")
        if self._scene_owned_assets and num_rounds != 1:
            raise NotImplementedError(
                "Fixed-scene place_a2b supports only one round"
            )
        if num_rounds == 1:
            return [
                {
                    role_id: self.get_role_candidates(role_id)[0]
                    for role_id in (PICK_ROLE, PLACE_ROLE)
                }
            ]

        pools = {
            role_id: self.get_role_candidates(role_id, swap=True)
            for role_id in (PICK_ROLE, PLACE_ROLE)
        }
        selectors = {
            role_id: create_selector("random", seed=seed, role_id=role_id)
            for role_id in pools
        }
        return [
            {
                role_id: selectors[role_id].select(pool, 1, round_idx)[0]
                for role_id, pool in pools.items()
            }
            for round_idx in range(num_rounds)
        ]

    def get_assets_cfg(self) -> dict[str, GroupAssetCfg]:
        """Register objects only when the task owns them."""
        if self._scene_owned_assets:
            return {}
        return super().get_assets_cfg()

    def get_event_cfg(self) -> EventManagerCfg:
        """Return reset events for all task objects."""
        terms: dict = {}

        # Order: place first (largest target), then pick, so the smaller
        # pick has more room when sampling around it. Distractors come last.
        actor_names = [
            *(spec.scene_name for spec in self.assets.by_role(PLACE_ROLE)),
            *(spec.scene_name for spec in self.assets.by_role(PICK_ROLE)),
            *(spec.scene_name for spec in self.distractors),
        ]

        if actor_names and not self._scene_owned_assets:
            terms["random_pose_event"] = PoseResetTermCfg(
                asset_cfgs=[SceneEntityCfg(name=name) for name in actor_names],
                trigger_topic="reset",
                mode=self.params.pose_reset.mode,
                pose_range=dict(self.params.pose_reset.pose_range),
                absolute_sampling=True,
                min_separation=self.params.pose_reset.min_separation,
                max_retries=256,
                group_key="manipulation_objects",
                clear_cross_group_cache=True,
            )

        light_reset_cfg = self.params.light_reset
        if light_reset_cfg is not None and light_reset_cfg.enabled:
            terms["light_reset_event"] = LightResetTermCfg(
                asset_cfgs=[
                    SceneEntityCfg(name=name)
                    for name in light_reset_cfg.asset_names
                ],
                trigger_topic="reset",
                randomize_color=light_reset_cfg.randomize_color,
                color_temperature_range=(
                    light_reset_cfg.color_temperature_range
                ),
                rgb_noise=light_reset_cfg.rgb_noise,
                randomize_intensity=light_reset_cfg.randomize_intensity,
                intensity_range=light_reset_cfg.intensity_range,
                randomize_position=light_reset_cfg.randomize_position,
                position_cfg=light_reset_cfg.position_cfg,
                crazy_randomization_rate=(
                    light_reset_cfg.crazy_randomization_rate
                ),
            )

        texture_reset_cfg = self.params.texture_reset
        if texture_reset_cfg is not None and texture_reset_cfg.enabled:
            terms["texture_reset_event"] = TextureResetTermCfg(
                asset_cfgs=[
                    SceneEntityCfg(name=name)
                    for name in texture_reset_cfg.asset_names
                ],
                trigger_topic="reset",
                variant_set_name=texture_reset_cfg.variant_set_name,
                variant_sort=texture_reset_cfg.variant_sort,
                variant_index_range=texture_reset_cfg.variant_index_range,
            )

        terms.update(build_camera_reset_terms(self.params.camera_reset))
        return EventManagerCfg(terms=terms)

    def rigid_pnp_rubric(self) -> RigidPnPRubric:
        """Declare the original rubric used for rigid receiver steps."""
        return RigidPnPRubric(self.params.reach_dwell_steps)

    def build_validator(
        self,
        context: ValidatorContext | None = None,
    ) -> Validator:
        """Build the task validator for place-a2b evaluation.

        Scores whichever objects the roles name right now, so rebinding
        them between episodes moves both targets without rebuilding
        anything.

        Returns:
            Validator: Task-specific success/progress validator.
        """
        if context is None or context.robot is None:
            raise ValueError(
                "PlaceA2BTask.build_validator() requires ValidatorContext "
                "with robot data."
            )
        metric_store = MetricStore(RoleScope.from_task(self))
        articulated_receiver = isinstance(
            self.place_object, ArticulatedObjectSpec
        )
        placement_checkers = (
            (
                PlacementGeometryChecker(
                    PICK_ROLE,
                    PLACE_ROLE,
                    height_tolerance=self.params.placement_height_tolerance,
                ),
                StationaryChecker(),
            )
            if articulated_receiver
            else None
        )
        rubric = self.rigid_pnp_rubric()
        checker_suite = rubric.measurements.suite(placement_checkers)
        condition = counterfactual_condition_for_task(self)
        if condition is not None:
            spec = self._get_counterfactual_spec(
                condition=condition,
                metric_store=metric_store,
            )
            return CounterfactualValidator(
                context=context,
                checker_suite=checker_suite,
                metric_store=metric_store,
                spec=spec,
            )

        if self.params.logic_mode is not None:
            tracker = CounterfactualStageTracker(
                metric_store=metric_store,
                role_id=PICK_ROLE,
                stages=(
                    CounterfactualStageSpec(
                        "reach",
                        ("reached",),
                        self.params.reach_dwell_steps,
                    ),
                    CounterfactualStageSpec("contact", ("contacted",)),
                    CounterfactualStageSpec("grasp", ("grasped",)),
                    CounterfactualStageSpec("lift", ("lifted", "grasped")),
                ),
            )
            return Validator(
                context=context,
                checker_suite=checker_suite,
                metric_store=metric_store,
                criteria=[
                    *[
                        LogicStageSelector(
                            tracker=tracker,
                            context=context,
                            role_id=PICK_ROLE,
                            stage=stage,
                        )
                        for stage in ("reach", "contact", "grasp", "lift")
                    ],
                    LogicPlacePairSelector(
                        tracker=tracker,
                        metric_store=metric_store,
                        context=context,
                        pick_role=PICK_ROLE,
                        place_role=PLACE_ROLE,
                    ),
                ],
                criteria_name=[
                    "reach_pick",
                    "contact_pick",
                    "grasp_pick",
                    "lift_pick",
                    "place",
                ],
            )

        return rubric.bound_validator(
            metric_store,
            context,
            self.resolve_place_entities,
            checker_suite=checker_suite,
            articulated_dwell=(
                self.params.placement_dwell_steps
                if articulated_receiver
                else None
            ),
        )

    def resolve_logic_episode(self, *, seed: int) -> PlaceA2BLogicEpisode:
        if self.params.logic_mode is None:
            raise RuntimeError(
                "logic_mode is not enabled on this PlaceA2BTask."
            )
        pick_specs = self._role_candidate_specs(
            PICK_ROLE, include_clutter=True
        )
        place_specs = self._role_candidate_specs(
            PLACE_ROLE, include_clutter=True
        )
        self._logic_episode = resolve_place_a2b_episode(
            logic_mode=self.params.logic_mode,
            logic_role=self.params.logic_role,
            pick_specs=pick_specs,
            place_specs=place_specs,
            seed=seed,
        )
        return self._logic_episode

    @property
    def valid_logic_picks(self) -> tuple[str, ...]:
        if self._logic_episode is None:
            return (self.pick_object.scene_name,)
        return self._logic_episode.valid_picks

    @property
    def valid_logic_places(self) -> tuple[str, ...]:
        if self._logic_episode is None:
            return (self.place_object.scene_name,)
        return self._logic_episode.valid_places

    def _get_logic_pnp_spec(
        self,
        *,
        metric_store: MetricStore,
        context: ValidatorContext,
    ) -> CounterfactualSpec:
        """Track valid (pick, place) pairs independently."""
        tracker = CounterfactualStageTracker(
            metric_store=metric_store,
            role_id=PICK_ROLE,
            stages=(
                CounterfactualStageSpec(
                    "reach",
                    ("reached",),
                    self.params.reach_dwell_steps,
                ),
                CounterfactualStageSpec("contact", ("contacted",)),
                CounterfactualStageSpec("grasp", ("grasped",)),
                CounterfactualStageSpec("lift", ("lifted", "grasped")),
            ),
        )

        def _valid_pick_stage(stage: str):
            def _check(env: Any = None, env_idx: int = 0) -> bool:
                allowed = {
                    ref.scene_name
                    for ref in (
                        context.role_registry.resolve(
                            PICK_ROLE, env_idx=env_idx
                        )
                        if isinstance(
                            context.role_registry.resolve(
                                PICK_ROLE, env_idx=env_idx
                            ),
                            list,
                        )
                        else [
                            context.role_registry.resolve(
                                PICK_ROLE, env_idx=env_idx
                            )
                        ]
                    )
                }
                completed = tracker.completed_entities(stage, env_idx=env_idx)
                return any(entity in allowed for entity in completed)

            return _check

        def _valid_place_pair(env: Any = None, env_idx: int = 0) -> bool:
            allowed_picks = {
                ref.scene_name
                for ref in (
                    context.role_registry.resolve(PICK_ROLE, env_idx=env_idx)
                    if isinstance(
                        context.role_registry.resolve(
                            PICK_ROLE, env_idx=env_idx
                        ),
                        list,
                    )
                    else [
                        context.role_registry.resolve(
                            PICK_ROLE, env_idx=env_idx
                        )
                    ]
                )
            }
            allowed_places = {
                ref.scene_name
                for ref in (
                    context.role_registry.resolve(PLACE_ROLE, env_idx=env_idx)
                    if isinstance(
                        context.role_registry.resolve(
                            PLACE_ROLE, env_idx=env_idx
                        ),
                        list,
                    )
                    else [
                        context.role_registry.resolve(
                            PLACE_ROLE, env_idx=env_idx
                        )
                    ]
                )
            }
            lifted = set(tracker.completed_entities("lift", env_idx=env_idx))
            current = metric_store.current
            if not current.global_values.get("gripper_open", False):
                return False
            within = current.binary.get("within_xy", {})
            for (src, dst), inside in within.items():
                if (
                    inside
                    and src in allowed_picks
                    and src in lifted
                    and dst in allowed_places
                ):
                    return True
            return False

        def rubric(reached: Mapping[str, bool]) -> tuple[bool, float]:
            success = reached["placed"]
            return success, 1.0 if success else 0.0

        return CounterfactualSpec(
            criteria=(
                _valid_pick_stage("reach"),
                _valid_pick_stage("contact"),
                _valid_pick_stage("grasp"),
                _valid_pick_stage("lift"),
                _valid_place_pair,
            ),
            criteria_name=(
                "any_reached",
                "any_contacted",
                "any_grasped",
                "any_lifted",
                "placed",
            ),
            rubric=rubric,
        )

    def _get_counterfactual_spec(
        self,
        *,
        condition: CounterfactualCondition,
        metric_store: MetricStore,
    ) -> CounterfactualSpec:
        """Return PlaceA2B-specific counterfactual metrics and rubric."""
        if (
            condition == "generic_object"
            and self.instruction is not None
            and self.instruction.template != "place_a2b_generic_object"
        ):
            raise ValueError(
                "PlaceA2B generic counterfactual evaluation requires the "
                "'place_a2b_generic_object' instruction template."
            )

        def rubric(reached: Mapping[str, bool]) -> tuple[bool, float]:
            success = (
                reached["any_placed"]
                if condition == "generic_object"
                else not any(reached.values())
            )
            return success, 1.0 if success else 0.0

        tracker = CounterfactualStageTracker(
            metric_store=metric_store,
            role_id=PICK_ROLE,
            stages=(
                CounterfactualStageSpec(
                    "reach",
                    ("reached",),
                    self.params.reach_dwell_steps,
                ),
                CounterfactualStageSpec("contact", ("contacted",)),
                CounterfactualStageSpec("grasp", ("grasped",)),
                CounterfactualStageSpec("lift", ("lifted", "grasped")),
            ),
        )
        articulated_receiver = isinstance(
            self.place_object, ArticulatedObjectSpec
        )
        placed_and_released = CounterfactualStageRelationSelector(
            tracker=tracker,
            completed_stage="lift",
            object_role=PLACE_ROLE,
            relation_metric=(
                "placement_geometry" if articulated_receiver else "within_xy"
            ),
            excluded_subject_metrics=("contacted",),
            dwell_steps=(
                self.params.placement_dwell_steps
                if articulated_receiver
                else 1
            ),
        )
        if condition == "generic_object":
            criteria = (
                *(
                    CounterfactualStageSelector(tracker, stage)
                    for stage in ("reach", "contact", "grasp", "lift")
                ),
                (placed_and_released, [3]),
            )
        else:
            criteria = (
                CounterfactualStageSelector(tracker, "reach"),
                AnyRoleMetricSelector(
                    metric_store=metric_store,
                    role_id=PICK_ROLE,
                    metric="contacted",
                ),
                AnyRoleMetricSelector(
                    metric_store=metric_store,
                    role_id=PICK_ROLE,
                    metric="grasped",
                ),
                AnyRoleMetricSelector(
                    metric_store=metric_store,
                    role_id=PICK_ROLE,
                    metric="lifted",
                ),
                placed_and_released,
            )
        return CounterfactualSpec(
            criteria=criteria,
            criteria_name=(
                "any_reached",
                "any_contacted",
                "any_grasped",
                "any_lifted",
                "any_placed",
            ),
            rubric=rubric,
        )

    def build_instruction_context(
        self,
        env: Any,
        *,
        actor_description_seed: int,
        context: ValidatorContext | None = None,
    ) -> dict[str, InstructionActor | dict[str, Any]]:
        """Describe whichever objects the roles name right now."""
        if context is None:
            raise ValueError(
                "PlaceA2BTask.build_instruction_context() requires a "
                "ValidatorContext to resolve role bindings."
            )
        if self.instruction is None or isinstance(
            self.instruction, LiteralInstruction
        ):
            return {}
        counterfactual_actors = counterfactual_instruction_actors(self)
        if counterfactual_actors is not None:
            return counterfactual_actors

        if self.params.logic_mode is not None:
            episode = self.resolve_logic_episode(seed=actor_description_seed)
            context.role_registry.bind_many(
                0,
                PICK_ROLE,
                [TargetRef(name) for name in episode.valid_picks],
            )
            context.role_registry.bind_many(
                0,
                PLACE_ROLE,
                [TargetRef(name) for name in episode.valid_places],
            )
            mode = self.instruction.actor_description_mode
            if episode.logic_role == "pick":
                place_actor = InstructionActor.from_rigid_object(
                    env.scene[episode.valid_places[0]],
                    actor_description_mode=mode,
                    actor_description_seed=actor_description_seed,
                )
                if episode.logic_mode == "or":
                    c1, c2 = episode.instruction_categories
                    return {
                        "actor1": InstructionActor(
                            uuid=f"logic_pnp_pick_1_{c1}",
                            description=c1,
                            raw_description=c1,
                            seen_descriptions=[c1],
                            unseen_descriptions=[c1],
                            category=c1,
                        ),
                        "actor1_alt": InstructionActor(
                            uuid=f"logic_pnp_pick_2_{c2}",
                            description=c2,
                            raw_description=c2,
                            seen_descriptions=[c2],
                            unseen_descriptions=[c2],
                            category=c2,
                        ),
                        "actor2": place_actor,
                    }
                c1 = episode.instruction_categories[0]
                return {
                    "actor1": InstructionActor(
                        uuid=f"logic_pnp_pick_not_{c1}",
                        description=c1,
                        raw_description=c1,
                        seen_descriptions=[c1],
                        unseen_descriptions=[c1],
                        category=c1,
                    ),
                    "scope_name": episode.scope_name or "object",
                    "actor2": place_actor,
                }
            # logic_role == "place"
            pick_actor = InstructionActor.from_rigid_object(
                env.scene[episode.valid_picks[0]],
                actor_description_mode=mode,
                actor_description_seed=actor_description_seed,
            )
            if episode.logic_mode == "or":
                c1, c2 = episode.instruction_categories
                return {
                    "actor1": pick_actor,
                    "actor2": InstructionActor(
                        uuid=f"logic_pnp_place_1_{c1}",
                        description=c1,
                        raw_description=c1,
                        seen_descriptions=[c1],
                        unseen_descriptions=[c1],
                        category=c1,
                    ),
                    "actor2_alt": InstructionActor(
                        uuid=f"logic_pnp_place_2_{c2}",
                        description=c2,
                        raw_description=c2,
                        seen_descriptions=[c2],
                        unseen_descriptions=[c2],
                        category=c2,
                    ),
                }
            c1 = episode.instruction_categories[0]
            return {
                "actor1": pick_actor,
                "actor2": InstructionActor(
                    uuid=f"logic_pnp_place_not_{c1}",
                    description=c1,
                    raw_description=c1,
                    seen_descriptions=[c1],
                    unseen_descriptions=[c1],
                    category=c1,
                ),
            }

        pick_target = context.role_registry.resolve_one(PICK_ROLE)
        place_target = context.role_registry.resolve_one(PLACE_ROLE)
        place_actor: InstructionActor | dict[str, Any]
        if (
            place_target.semantic_name is not None
            or place_target.placement_region is not None
            or isinstance(
                self.assets.flatten()[place_target.scene_name],
                ArticulatedObjectSpec,
            )
        ):
            place_asset = env.scene[place_target.scene_name]
            actor = InstructionActor.from_articulation(
                place_asset,
                actor_description_mode=self.instruction.actor_description_mode,
                actor_description_seed=actor_description_seed,
            )
            description = place_target.placement_region
            if description is None and place_target.semantic_name is not None:
                joint = get_joint(
                    place_asset.cfg.joint_operations,
                    place_target.semantic_name,
                )
                description = joint.semantic_name
            if description is None:
                place_actor = actor
            else:
                place_actor = dataclasses.asdict(actor)
                place_actor.update(
                    {
                        "description": (f"{actor.description}, {description}"),
                        "joint_description": description,
                    }
                )
        else:
            place_actor = InstructionActor.from_rigid_object(
                env.scene[place_target.scene_name],
                actor_description_mode=self.instruction.actor_description_mode,
                actor_description_seed=actor_description_seed,
            )
        return {
            "actor1": InstructionActor.from_rigid_object(
                env.scene[pick_target.scene_name],
                actor_description_mode=self.instruction.actor_description_mode,
                actor_description_seed=actor_description_seed,
            ),
            "actor2": place_actor,
        }
