# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.

"""Resolve reviewed native task queries against inspected scene evidence."""

from __future__ import annotations
import math
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat, model_validator
from typing_extensions import Self

from robo_orchard_sim.benchmark.composite.target_resolver import (
    GeometryTolerance,
    ObjectQuery,
    TargetCandidate,
    TargetQuery,
    resolve_target,
)
from robo_orchard_sim.orchard_env.task_templates.composite_params import (
    NonemptyText,
)
from robo_orchard_sim.task_components.role_registry import TargetRef

_TOLERANCE = GeometryTolerance()


class NativeQuery(BaseModel, extra="forbid"):
    """A single object by default; collections require explicit opt-in."""

    category: NonemptyText | None = None
    scene_name: NonemptyText | None = None
    attributes: dict[Literal["color", "shape", "material"], NonemptyText] = (
        Field(default_factory=dict)
    )
    many: bool = False
    selector: (
        Literal[
            "leftmost",
            "rightmost",
            "frontmost",
            "backmost",
            "nearest",
            "farthest",
            "between",
            "tallest",
            "shortest",
            "smallest",
            "largest",
        ]
        | None
    ) = None
    reference: NativeQuery | None = None
    second_reference: NativeQuery | None = None
    metric: Literal["volume", "footprint", "longest_side"] | None = None

    @model_validator(mode="after")
    def validate_selector(self) -> Self:
        relative = self.selector in {"nearest", "farthest", "between"}
        if relative != (self.reference is not None) or (
            (self.selector == "between") != (self.second_reference is not None)
        ):
            raise ValueError("Wrong number of references for selector")
        if (self.selector in {"smallest", "largest"}) != (
            self.metric is not None
        ):
            raise ValueError("Specify a size metric only for smallest/largest")
        if self.many and self.selector:
            raise ValueError(
                "A collection cannot use a single-target selector"
            )
        return self


class PlacementQuery(BaseModel, extra="forbid"):
    """One or more items with a single destination."""

    item: NativeQuery
    receiver: NativeQuery


class JointQuery(BaseModel, extra="forbid"):
    """A reviewed interval or a state backed by joint metadata."""

    object: NativeQuery
    semantic_name: NonemptyText
    position_range: tuple[FiniteFloat, FiniteFloat] | None = None
    state: Literal["open", "closed"] | None = None

    @model_validator(mode="after")
    def validate_interval(self) -> Self:
        if (self.position_range is None) == (self.state is None):
            raise ValueError("Specify exactly one of position_range or state")
        return self


class ExcludeQuery(BaseModel, extra="forbid"):
    """Forbidden lifts and joint intervals enforced at every step."""

    objects: list[NativeQuery] = Field(default_factory=list)
    joints: list[JointQuery] = Field(default_factory=list)


class RoleParams(BaseModel, extra="forbid"):
    instruction: NonemptyText
    role_queries: dict[Literal["pick", "place"], NativeQuery]


class SortingParams(BaseModel, extra="forbid"):
    instruction: NonemptyText
    placements: list[PlacementQuery] = Field(min_length=1)


class ExclusionParams(SortingParams):
    placements: list[PlacementQuery] = Field(default_factory=list)
    joint_goals: list[JointQuery] = Field(default_factory=list)
    exclude: ExcludeQuery


def _between(candidate, start, end):
    delta = [end[axis] - start[axis] for axis in range(2)]
    length = math.hypot(*delta)
    epsilon = _TOLERANCE.position
    if length <= epsilon:
        raise ValueError("Between references coincide in XY")
    center = candidate["center_world"]
    projection = (
        sum((center[axis] - start[axis]) * delta[axis] for axis in range(2))
        / length
    )
    if not epsilon < projection < length - epsilon:
        return False
    lower, upper = candidate["bounds_world"]
    entry, exit_at = 0.0, 1.0
    for axis, step in enumerate(delta):
        low = lower[axis] - start[axis] - epsilon
        high = upper[axis] - start[axis] + epsilon
        if step == 0:
            if not low <= 0 <= high:
                return False
        else:
            first, last = sorted((low / step, high / step))
            entry, exit_at = max(entry, first), min(exit_at, last)
    return entry <= exit_at


def _measure(candidate, query, reference):
    if reference is not None:
        return math.dist(candidate["center_world"], reference["center_world"])
    dimensions = [
        high - low
        for low, high in zip(*candidate["bounds_world"], strict=True)
    ]
    if query.metric == "volume":
        return math.pow(math.prod(dimensions), 1 / 3)
    if query.metric == "footprint":
        return math.sqrt(dimensions[0] * dimensions[1])
    if query.metric == "longest_side":
        return max(dimensions)
    return dimensions[2]


def _matches(
    query, instances, *, spec_type=None, tag=None, allow_many=False, omit=None
):
    if query.many and not allow_many:
        raise ValueError("This role requires one object")
    matches = [
        item
        for item in instances
        if item["scene_name"] != omit
        and (not spec_type or item["spec_type"] == spec_type)
        and (not tag or tag in item["tags"])
        and (not query.scene_name or item["scene_name"] == query.scene_name)
        and (not query.category or item["category"] == query.category)
        and all(
            value in item["attributes"].get(key, ())
            for key, value in query.attributes.items()
        )
    ]
    references = [
        _matches(ref, instances)[0]
        for ref in (query.reference, query.second_reference)
        if ref is not None
    ]
    matches = [item for item in matches if item not in references]
    selector = query.selector
    if selector == "between":
        start, end = [ref["center_world"] for ref in references]
        matches = [item for item in matches if _between(item, start, end)]
    elif selector in {"leftmost", "rightmost", "frontmost", "backmost"}:
        target = resolve_target(
            TargetQuery(object=ObjectQuery(selector=selector)),
            [
                TargetCandidate(
                    TargetRef(item["scene_name"]),
                    item["spec_type"],
                    item["category"],
                    item["center_world"],
                )
                for item in matches
            ],
        )
        matches = [
            item for item in matches if item["scene_name"] == target.scene_name
        ]
    elif selector and matches:
        reference = references[0] if references else None
        values = [_measure(item, query, reference) for item in matches]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Non-finite target geometry")
        extreme = (
            max if selector in {"farthest", "tallest", "largest"} else min
        )
        best = extreme(values)
        tolerance = _TOLERANCE.distance if reference else _TOLERANCE.position
        matches = [
            item
            for item, value in zip(matches, values, strict=True)
            if abs(value - best) <= tolerance
        ]
    if not matches:
        raise ValueError(f"No eligible target for {query}")
    if not query.many and len(matches) != 1:
        names = [item["scene_name"] for item in matches]
        raise ValueError(f"Ambiguous target candidates: {names}")
    return matches


def _rigid(query, instances, **kwargs):
    return [
        item["scene_name"]
        for item in _matches(
            query, instances, spec_type="usd.rigid_object", **kwargs
        )
    ]


def _state_range(part, state):
    name = part["joint_name"]
    limits = part.get("joint_limits")
    kind = part.get("joint_kind")
    if not limits or kind not in {"linear", "angular"}:
        raise ValueError(f"Missing joint limits or kind: {name}")
    lower, upper = limits
    operations = part.get("operation_metadata", {})
    opening = operations.get("open", {})
    start = opening.get("initial_joint_position")
    opened = opening.get("target_joint_fraction")
    closed = operations.get("close", {}).get("target_joint_fraction")
    if (
        not math.isfinite(upper - lower)
        or upper <= lower
        or start is None
        or opened is None
        or closed is None
        or not 0 <= opened <= 1
        or not 0 <= closed <= 1
    ):
        raise ValueError(f"Missing or invalid open/close evidence: {name}")
    if math.isclose(start, lower, abs_tol=1e-6):
        shut, end = lower, upper
    elif math.isclose(start, upper, abs_tol=1e-6):
        shut, end = upper, lower
    else:
        raise ValueError(f"Unclear closed endpoint: {name}")
    tolerance = 0.01 if kind == "linear" else 0.0873
    threshold = lower + opened * (upper - lower)
    close_target = lower + closed * (upper - lower)
    if (
        abs(close_target - shut) > tolerance + 1e-7
        or abs(threshold - shut) <= tolerance + 1e-7
    ):
        raise ValueError(f"Conflicting open/close targets: {name}")
    if state == "closed":
        bounds = [shut - tolerance, shut + tolerance]
    else:
        margin = math.copysign(0.005, end - shut) if kind == "linear" else 0
        bounds = sorted([threshold, end + margin])
    return bounds


def _joint(query, instances, *, excluded=False):
    parent = _matches(query.object, instances, spec_type="usd.articulation")[0]
    parts = [
        part
        for part in parent["parts"]
        if part["semantic_name"] == query.semantic_name
    ]
    if len(parts) != 1:
        raise ValueError(f"Missing or ambiguous joint: {query.semantic_name}")
    part = parts[0]
    scene_name = parent["scene_name"]
    joint_name = part["joint_name"]
    if query.position_range is None:
        bounds = _state_range(part, query.state)
    else:
        bounds = list(query.position_range)
        limits = part.get("joint_limits")
        if (
            not excluded
            and limits is not None
            and (bounds[1] < limits[0] or bounds[0] > limits[1])
        ):
            raise ValueError(
                f"Position range {bounds} is outside joint limits {limits} "
                f"for {scene_name}/{joint_name}"
            )
    if excluded:
        position = part.get("position")
        if (
            position is None
            or not math.isfinite(position)
            or not bounds[0] <= position <= bounds[1]
        ):
            raise ValueError(
                f"Invalid initial position {position} for excluded joint "
                f"{scene_name}/{joint_name}; expected {bounds}"
            )
    return {
        "scene_name": scene_name,
        "joint": joint_name,
        "position_range": bounds,
    }


def resolve_native_params(
    task_type: str, params: dict, instances: list
) -> dict:
    """Compile queries to benchmark fields, never carrying queries forward."""
    if task_type in {"pick_category", "place_a2b"}:
        roles = RoleParams.model_validate(params)
        queries = roles.role_queries
        placing = task_type == "place_a2b"
        required = {"pick", "place"} if placing else {"pick"}
        if queries.keys() != required:
            raise ValueError(f"{task_type} requires roles {sorted(required)}")
        receiver = (
            _rigid(queries["place"], instances, tag="is_container")[0]
            if placing
            else None
        )
        pick = _rigid(
            queries["pick"],
            instances,
            tag="has_interactive_poses" if placing else None,
            omit=receiver,
        )[0]
        bindings = {"pick": {"scene_name": pick}}
        if receiver is not None:
            bindings["place"] = {"scene_name": receiver}
        return {"instruction": roles.instruction, "role_bindings": bindings}
    if task_type not in {"sorting", "exclusion"}:
        raise ValueError(f"Unsupported task type: {task_type}")
    model = ExclusionParams if task_type == "exclusion" else SortingParams
    goals = model.model_validate(params)
    result = {"instruction": goals.instruction}
    placements = []
    for pair in goals.placements:
        receiver = _rigid(pair.receiver, instances, tag="is_container")[0]
        for item in _rigid(
            pair.item, instances, allow_many=True, omit=receiver
        ):
            placements.append({"item": item, "receiver": receiver})
    if placements:
        result["placements"] = placements
    if isinstance(goals, ExclusionParams):
        if not placements and not goals.joint_goals:
            raise ValueError("Exclusion requires a positive goal")
        if goals.joint_goals:
            result["joint_goals"] = [
                _joint(goal, instances) for goal in goals.joint_goals
            ]
        exclude = {}
        if goals.exclude.objects:
            exclude["objects"] = [
                name
                for query in goals.exclude.objects
                for name in _rigid(query, instances, allow_many=True)
            ]
        if goals.exclude.joints:
            exclude["joints"] = [
                _joint(goal, instances, excluded=True)
                for goal in goals.exclude.joints
            ]
        if not exclude:
            raise ValueError(
                "Exclusion requires a forbidden lift or a joint interval"
            )
        result["exclude"] = exclude
    return result
