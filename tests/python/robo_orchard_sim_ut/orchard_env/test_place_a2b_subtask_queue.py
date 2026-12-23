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

"""Task-generated pick-place queues over existing scene targets."""

from __future__ import annotations
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from robo_orchard_sim.orchard_env.assets import RigidObjectSpec
from robo_orchard_sim.orchard_env.assets.task_assets import TaskAssets

if TYPE_CHECKING:
    from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
        PlaceA2BTask,
    )


@pytest.fixture
def queue_task(tmp_path: Path) -> PlaceA2BTask:
    import_module("isaaclab.envs")
    from robo_orchard_sim.orchard_env.task_templates.place_a2b_task import (
        PlaceA2BTask,
    )

    def object_spec(name: str) -> RigidObjectSpec:
        return RigidObjectSpec(
            name=name,
            usd_path=str(tmp_path / f"{name}.usd"),
            uuid=f"uuid-{name}",
            category=name,
        )

    return PlaceA2BTask(
        TaskAssets(
            role_candidates={
                "pick": [object_spec("pick_0")],
                "distractors_pick": [
                    object_spec("pick_1"),
                    object_spec("pick_2"),
                ],
                "place": [object_spec("place_0")],
                "distractors_place": [
                    object_spec("place_1"),
                    object_spec("place_2"),
                ],
            }
        )
    )


@pytest.mark.parametrize("num_rounds", [2, 8])
def test_subtask_queue_same_seed_returns_reproducible_requested_rounds(
    queue_task: PlaceA2BTask, num_rounds: int
) -> None:
    queue = queue_task.build_subtask_queue(42, num_rounds)
    assert len(queue) == num_rounds
    assert queue == queue_task.build_subtask_queue(42, num_rounds)


def test_subtask_queue_multiple_cycles_changes_adjacent_pick(
    queue_task: PlaceA2BTask,
) -> None:
    queue = queue_task.build_subtask_queue(42, 8)
    picks = [bindings["pick"] for bindings in queue]
    assert all(
        previous != current
        for previous, current in zip(picks, picks[1:], strict=False)
    )


def test_subtask_queue_single_round_keeps_declared_targets(
    queue_task: PlaceA2BTask,
) -> None:
    assert queue_task.build_subtask_queue(42, 1) == [
        {
            role_id: queue_task.get_role_candidates(role_id)[0]
            for role_id in ("pick", "place")
        }
    ]


@pytest.mark.parametrize("role_id", ["pick", "place"])
def test_subtask_queue_role_bindings_stay_in_existing_candidate_pool(
    queue_task: PlaceA2BTask, role_id: str
) -> None:
    queue = queue_task.build_subtask_queue(42, 8)
    candidates = queue_task.get_role_candidates(role_id, swap=True)
    assert all(bindings[role_id] in candidates for bindings in queue)


@pytest.mark.parametrize("num_rounds", [0, True])
def test_subtask_queue_invalid_round_count_raises_value_error(
    queue_task: PlaceA2BTask, num_rounds: Any
) -> None:
    with pytest.raises(ValueError, match="num_rounds"):
        queue_task.build_subtask_queue(42, num_rounds)
