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

"""Benchmark definition for generated-USD Exclusion tasks."""

from robo_orchard_sim.benchmark.manipulation.sorting.sorting_env import (
    SortingTaskDefinition,
    bind_placement_assets,
    require_rigid_instance,
)
from robo_orchard_sim.benchmark.registration import register_task


@register_task
class ExclusionTaskDefinition(SortingTaskDefinition):
    """Bind the explicit placement, lift and joint targets to a scene."""

    namespace = "exclusion"

    @classmethod
    def _build_bound_task(cls, scene, registry, task_params, instruction):
        from robo_orchard_sim.orchard_env.task_templates import (
            exclusion_task,
        )

        params = exclusion_task.ExclusionTaskParams.model_validate(task_params)
        assets = bind_placement_assets(
            scene, registry, params.placements, task_name=cls.namespace
        )
        assets.role_candidates["exclude"] = [
            require_rigid_instance(scene, name, label="exclusion object")
            for name in params.exclude.objects
        ]
        joint_goals = (*params.joint_goals, *params.exclude.joints)
        if joint_goals:
            instances = {
                instance.scene_name: instance
                for instance in scene.source.instances
            }
            for goal in joint_goals:
                instance = instances.get(goal.scene_name)
                if (
                    instance is None
                    or instance.spec_type != "usd.articulation"
                    or not any(
                        joint.name == goal.joint
                        for joint in instance.joint_states
                    )
                ):
                    raise ValueError(
                        f"Unknown exclusion joint {goal.joint!r} "
                        f"on articulation {goal.scene_name!r}."
                    )
        task_type = (
            exclusion_task.ExclusionTask
            if params.placements
            else exclusion_task.JointOnlyExclusionTask
        )
        return task_type(assets=assets, params=params, instruction=instruction)
