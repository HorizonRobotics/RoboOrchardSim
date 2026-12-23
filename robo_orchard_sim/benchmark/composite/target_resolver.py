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

"""Compile restricted geometric queries into stable, original TargetRefs."""

from __future__ import annotations
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import ConfigDict, Field, model_validator
from robo_orchard_core.utils.config import Config
from typing_extensions import Self

from robo_orchard_sim.contracts.articulated_operation import (
    ArticulatedOperation,
)
from robo_orchard_sim.orchard_env.task_templates.composite_params import (
    NonemptyText,
)
from robo_orchard_sim.task_components.role_registry import TargetRef

Selector = Literal[
    "left",
    "right",
    "leftmost",
    "rightmost",
    "front",
    "back",
    "frontmost",
    "backmost",
    "in_front_of",
    "behind",
    "nearest",
]
Vector3 = tuple[float, float, float]


class GeometryTolerance(Config):
    """Absolute position and distance comparison tolerances in meters."""

    model_config = ConfigDict(extra="forbid")

    position: float = Field(default=1e-5, ge=0, allow_inf_nan=False)
    distance: float = Field(default=1e-5, ge=0, allow_inf_nan=False)


class ObjectQuery(Config):
    """Filter whole instances, then apply one explicit geometric selector."""

    model_config = ConfigDict(extra="forbid")

    category: NonemptyText | None = None
    attributes: dict[Literal["color", "shape", "material"], NonemptyText] = (
        Field(default_factory=dict)
    )
    scene_name: NonemptyText | None = None
    spec_type: Literal["usd.rigid_object", "usd.articulation"] | None = None
    selector: Selector | None = None
    frame: NonemptyText = "world"
    reference: ObjectQuery | None = None
    distance_metric: Literal["euclidean_3d"] = "euclidean_3d"

    @model_validator(mode="after")
    def validate_reference(self) -> Self:
        """Never infer a reference object for relative relations."""
        relative = self.selector in {"nearest", "in_front_of", "behind"}
        if relative != (self.reference is not None):
            raise ValueError(
                "A reference is required only for relative queries"
            )
        return self


class PartQuery(Config):
    """Select an exact metadata name or a typed part by geometric height."""

    model_config = ConfigDict(extra="forbid")

    semantic_name: NonemptyText | None = None
    kind: Literal["drawer"] | None = None
    selector: Literal["top", "bottom"] | None = None
    frame: NonemptyText = "world"

    @model_validator(mode="after")
    def validate_selection(self) -> Self:
        """Keep exact names distinct from typed height descriptions."""
        if self.semantic_name is not None:
            if self.kind is not None or self.selector is not None:
                raise ValueError("Part name and kind/selector are exclusive")
        elif self.kind is None or self.selector is None:
            raise ValueError(
                "Part query needs semantic_name or kind + selector"
            )
        return self


class StepTargetReference(Config):
    """Identity reference to a role resolved in an earlier step."""

    model_config = ConfigDict(extra="forbid")

    step_id: NonemptyText
    role_id: NonemptyText


class TargetQuery(Config):
    """Generation-only query; final YAML contains only its TargetRef result."""

    model_config = ConfigDict(extra="forbid")

    object: ObjectQuery | None = None
    previous: StepTargetReference | None = None
    part: PartQuery | None = None
    operation: ArticulatedOperation | None = None

    @model_validator(mode="after")
    def validate_identity(self) -> Self:
        """Require exactly one identity source and a part for operations."""
        if (self.object is None) == (self.previous is None):
            raise ValueError("Exactly one of object and previous is required")
        if self.operation is not None and self.part is None:
            if self.previous is None:
                raise ValueError("An operation requires a part")
        return self


@dataclass(frozen=True)
class TargetCandidate:
    """Real registry metadata and composed whole-object or body geometry."""

    target: TargetRef
    spec_type: str
    category: str
    center_world: Vector3
    attributes: Mapping[str, frozenset[str]] = field(default_factory=dict)
    part_kind: str | None = None
    operations: frozenset[str] = frozenset()


def normalize_semantic_name(value: str) -> str:
    """Normalize only case, whitespace, underscores and hyphens."""
    return re.sub(r"[\s_-]+", " ", value.strip().casefold())


def _unique(candidates: Sequence[TargetCandidate]) -> TargetCandidate:
    if not candidates:
        raise ValueError("No valid target candidates")
    if len(candidates) != 1:
        names = ", ".join(str(candidate.target) for candidate in candidates)
        raise ValueError(f"Ambiguous target candidates: {names}")
    return candidates[0]


def _unique_extreme(
    candidates: Sequence[TargetCandidate],
    values: Sequence[float],
    *,
    largest: bool,
    tolerance: float,
) -> TargetCandidate:
    if not candidates:
        raise ValueError("No valid target candidates")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Target geometry must be finite")
    best = max(values) if largest else min(values)
    return _unique(
        [
            candidate
            for candidate, value in zip(candidates, values, strict=True)
            if math.isclose(value, best, rel_tol=0.0, abs_tol=tolerance)
        ]
    )


def _center(
    candidate: TargetCandidate, frame: str, frames: Mapping[str, Sequence]
) -> Vector3:
    center = candidate.center_world
    if len(center) != 3 or not all(math.isfinite(value) for value in center):
        raise ValueError(f"Invalid target geometry: {candidate.target}")
    if frame == "world":
        return center
    if frame not in frames:
        raise ValueError(f"Unknown reference frame: {frame}")
    transform = np.asarray(frames[frame], dtype=float)
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(transform[3], [0, 0, 0, 1])
    ):
        raise ValueError(f"Invalid reference frame: {frame}")
    try:
        local = np.linalg.solve(transform, [*center, 1.0])
    except np.linalg.LinAlgError as error:
        raise ValueError(f"Non-invertible reference frame: {frame}") from error
    return float(local[0]), float(local[1]), float(local[2])


def _resolve_object(
    query: ObjectQuery,
    candidates: Sequence[TargetCandidate],
    frames: Mapping[str, Sequence],
    tolerance: GeometryTolerance,
) -> TargetCandidate:
    matches = [
        candidate
        for candidate in candidates
        if candidate.target.semantic_name is None
        and (
            query.scene_name is None
            or query.scene_name == candidate.target.scene_name
        )
        and (query.category is None or query.category == candidate.category)
        and (query.spec_type is None or query.spec_type == candidate.spec_type)
        and all(
            value in candidate.attributes.get(name, frozenset())
            for name, value in query.attributes.items()
        )
    ]
    centers = [
        _center(candidate, query.frame, frames) for candidate in matches
    ]
    if query.selector is None:
        return _unique(matches)
    selector = query.selector
    if selector in {"nearest", "in_front_of", "behind"}:
        assert query.reference is not None
        reference = _resolve_object(
            query.reference, candidates, frames, tolerance
        )
        reference_center = _center(reference, query.frame, frames)
        if selector == "nearest":
            return _unique_extreme(
                matches,
                [math.dist(center, reference_center) for center in centers],
                largest=False,
                tolerance=tolerance.distance,
            )
        sign = 1 if selector == "in_front_of" else -1
        return _unique(
            [
                candidate
                for candidate, center in zip(matches, centers, strict=True)
                if sign * (center[0] - reference_center[0])
                > tolerance.position
            ]
        )
    if selector in {"left", "right", "front", "back"} and len(matches) != 2:
        if not matches:
            return _unique(matches)
        raise ValueError("Ambiguous plain direction requires two candidates")
    axis = 1 if selector in {"left", "right", "leftmost", "rightmost"} else 0
    return _unique_extreme(
        matches,
        [center[axis] for center in centers],
        largest=selector in {"left", "leftmost", "front", "frontmost"},
        tolerance=tolerance.position,
    )


def resolve_target(
    query: TargetQuery,
    candidates: Sequence[TargetCandidate],
    *,
    previous: Mapping[tuple[str, str], TargetRef] | None = None,
    frames: Mapping[str, Sequence] | None = None,
    tolerance: GeometryTolerance | None = None,
) -> TargetRef:
    """Return one identity without breaking ties by iteration order."""
    frame_map = frames or {}
    thresholds = tolerance or GeometryTolerance()
    if query.previous is not None:
        key = (query.previous.step_id, query.previous.role_id)
        if previous is None or key not in previous:
            raise ValueError(f"Unknown previous target reference: {key}")
        identity = previous[key]
        selected = _unique(
            [
                candidate
                for candidate in candidates
                if candidate.target.scene_name == identity.scene_name
                and candidate.target.semantic_name == identity.semantic_name
            ]
        )
    else:
        assert query.object is not None
        selected = _resolve_object(
            query.object, candidates, frame_map, thresholds
        )
    if query.part is not None:
        part = query.part
        matches = [
            candidate
            for candidate in candidates
            if candidate.target.scene_name == selected.target.scene_name
            and candidate.target.semantic_name is not None
            and candidate.spec_type == "usd.articulation"
        ]
        if part.semantic_name is not None:
            matches = [
                candidate
                for candidate in matches
                if candidate.target.semantic_name is not None
                and normalize_semantic_name(candidate.target.semantic_name)
                == normalize_semantic_name(part.semantic_name)
            ]
            selected = _unique(matches)
        else:
            matches = [
                candidate
                for candidate in matches
                if candidate.part_kind == part.kind
            ]
            selected = _unique_extreme(
                matches,
                [
                    _center(candidate, part.frame, frame_map)[2]
                    for candidate in matches
                ],
                largest=part.selector == "top",
                tolerance=thresholds.position,
            )
    if query.operation is not None:
        if query.operation not in selected.operations:
            raise ValueError(
                f"Unsupported operation {query.operation}: {selected.target}"
            )
    return TargetRef(
        selected.target.scene_name,
        selected.target.semantic_name,
        query.operation,
    )
