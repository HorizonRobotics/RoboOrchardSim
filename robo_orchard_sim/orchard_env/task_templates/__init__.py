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

"""Task templates exposed without eagerly importing the simulator."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robo_orchard_sim.orchard_env.task_templates.articulated import (
        AffordanceTask,
        AffordanceTaskParams,
        JointCloseTask,
        JointDirectionTask,
        JointDirectionTaskParams,
        JointOpenTask,
        JointOperationTask,
        JointOperationTaskParams,
    )
    from robo_orchard_sim.orchard_env.task_templates.pick_task import PickTask
    from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
        PlaceA2BTask,
    )
    from robo_orchard_sim.orchard_env.task_templates.stack_cubes_task import (
        StackCubesTask,
        StackCubesTaskParams,
    )
    from robo_orchard_sim.orchard_env.task_templates.task_base import TaskBase

__all__ = [
    "AffordanceTask",
    "AffordanceTaskParams",
    "JointCloseTask",
    "JointDirectionTask",
    "JointDirectionTaskParams",
    "JointOpenTask",
    "JointOperationTask",
    "JointOperationTaskParams",
    "TaskBase",
    "PickTask",
    "PlaceA2BTask",
    "StackCubesTask",
    "StackCubesTaskParams",
]

_PUBLIC_MODULES = {
    "AffordanceTask": "articulated",
    "AffordanceTaskParams": "articulated",
    "JointCloseTask": "articulated",
    "JointDirectionTask": "articulated",
    "JointDirectionTaskParams": "articulated",
    "JointOpenTask": "articulated",
    "JointOperationTask": "articulated",
    "JointOperationTaskParams": "articulated",
    "TaskBase": "task_base",
    "PickTask": "pick_task",
    "PlaceA2BTask": "place_a2b_task",
    "StackCubesTask": "stack_cubes_task",
    "StackCubesTaskParams": "stack_cubes_task",
}


def __getattr__(name: str) -> Any:
    """Resolve existing public task names on first use."""
    if name not in _PUBLIC_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f"{__name__}.{_PUBLIC_MODULES[name]}")
    value = vars(module)[name]
    globals()[name] = value
    return value
