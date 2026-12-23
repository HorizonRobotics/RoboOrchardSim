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

"""Shared task-definition registration helpers."""

from __future__ import annotations
from typing import TYPE_CHECKING, TypeVar, cast

from robo_orchard_sim.benchmark.base import TaskDefinition
from robo_orchard_sim.orchard_env.orchard_env import OrchardEnv
from robo_orchard_sim.task_components.instructions.counterfactual import (
    bind_instruction_assets,
    resolve_instruction_assets,
)

if TYPE_CHECKING:
    from robo_orchard_sim.asset_manager.resolver.asset_resolver import (
        AssetResolver,
    )
    from robo_orchard_sim.orchard_env.task_templates.task_base import TaskBase
    from robo_orchard_sim.task_components.role_registry import RoleRegistry
    from robo_orchard_sim.task_components.trajs_gen.base_executor import (
        BaseExecutorCfg,
    )

_TASK_REGISTRY: dict[str, type[TaskDefinition]] = {}
TaskDefinitionType = TypeVar("TaskDefinitionType", bound=TaskDefinition)


def register_task(
    task_definition: type[TaskDefinitionType],
) -> type[TaskDefinitionType]:
    """Register one task definition class under its namespace."""
    namespace = task_definition.namespace
    registered = _TASK_REGISTRY.get(namespace)
    if registered is task_definition:
        return task_definition
    if registered is not None:
        raise ValueError(f"Duplicate task name registered: {namespace!r}.")
    _TASK_REGISTRY[namespace] = task_definition
    return task_definition


def _get_task_definition(task_name: str) -> type[TaskDefinition]:
    """Fetch one registered task definition or raise a descriptive error."""
    try:
        return _TASK_REGISTRY[task_name]
    except KeyError as exc:
        known_tasks = ", ".join(sorted(_TASK_REGISTRY))
        raise KeyError(
            f"Unknown task name {task_name!r}. Known tasks: {known_tasks}."
        ) from exc


def build_task(
    task_name: str,
    resolver: "AssetResolver | None" = None,
    config_path: str | None = None,
) -> OrchardEnv:
    """Build a fresh orchard task lazily from its registered name.

    ``config_path`` optionally overrides the task definition's default
    YAML path for this build only.
    """
    task_definition = _get_task_definition(task_name)
    orchard_env = task_definition.build(
        resolver=resolver,
        config_path=config_path,
    )
    record = task_definition.resolve_record_config(config_path=config_path)
    orchard_env.record_image_fps = record.image_fps
    orchard_env.record_data_fps = record.data_fps
    from robo_orchard_sim.orchard_env.task_templates.composite_task import (
        CompositeTask,
    )

    task = orchard_env.task
    leaves = (
        [step.task for step in task.steps]
        if isinstance(task, CompositeTask)
        else [cast("TaskBase", task)]
    )
    for leaf in leaves:
        instruction = leaf.instruction
        if instruction is not None:
            actor_specs = resolve_instruction_assets(
                task=leaf,
                resolver=resolver,
            )
            if actor_specs:
                leaf.instruction = bind_instruction_assets(
                    instruction, actor_specs
                )
    return orchard_env


def build_task_atomic_action_plan(
    task_name: str,
    orchard_env: OrchardEnv,
    *,
    role_registry: RoleRegistry | None = None,
) -> list["BaseExecutorCfg"]:
    """Build the default atomic action plan from a registered task name."""
    task_definition = _get_task_definition(task_name)
    if role_registry is None:
        return task_definition.build_atomic_action_plan(orchard_env)
    return task_definition.build_atomic_action_plan(
        orchard_env, role_registry=role_registry
    )
