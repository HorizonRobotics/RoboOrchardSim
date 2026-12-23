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

"""Final composite task parameters without simulator or benchmark imports."""

from __future__ import annotations
from typing import Annotated, Literal

from pydantic import AfterValidator, ConfigDict, Field, field_validator
from robo_orchard_core.utils.config import Config

from robo_orchard_sim.task_components.role_registry import TargetRef

__all__ = ["CompositeNode", "CompositeTaskParams"]


def _require_nonempty_text(value: str) -> str:
    if not value.strip():
        raise ValueError("Text must not be empty or whitespace-only")
    return value


NonemptyText = Annotated[str, AfterValidator(_require_nonempty_text)]


class CompositeNode(Config):
    """One original leaf task bound to existing scene targets."""

    model_config = ConfigDict(extra="forbid")

    id: NonemptyText
    task_type: Literal["place_a2b", "affordance"]
    instruction: NonemptyText
    yaml: NonemptyText | None = None
    role_bindings: dict[NonemptyText, TargetRef]
    role_candidates: dict[NonemptyText, list[NonemptyText]] | None = None


class CompositeTaskParams(Config):
    """Complete user wording and an ordered, statically bound task queue."""

    model_config = ConfigDict(extra="forbid")

    full_instruction: NonemptyText
    subtask_queue: list[CompositeNode] = Field(min_length=1)

    @field_validator("subtask_queue")
    @classmethod
    def require_unique_node_ids(
        cls, nodes: list[CompositeNode]
    ) -> list[CompositeNode]:
        """Reject duplicate diagnostic IDs without restricting target reuse."""
        node_ids = [node.id for node in nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("subtask_queue contains duplicate node IDs")
        return nodes
