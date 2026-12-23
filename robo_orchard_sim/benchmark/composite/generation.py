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

"""Deterministic inspect/resolve/generate operations; no language model."""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import yaml
from pydantic import ConfigDict, Field, field_validator
from robo_orchard_core.utils.config import Config

from robo_orchard_sim.asset_manager.metadata.joint_operations import (
    load_articulation_metadata,
)
from robo_orchard_sim.benchmark.base import (
    EmbodimentConfig,
    RecordConfig,
    SceneConfig,
    TaskDefinitionConfig,
)
from robo_orchard_sim.benchmark.composite.config import _resolve_path
from robo_orchard_sim.benchmark.composite.target_resolver import (
    GeometryTolerance,
    TargetCandidate,
    TargetQuery,
    normalize_semantic_name,
    resolve_target,
)
from robo_orchard_sim.orchard_env.task_templates.composite_params import (
    CompositeTaskParams,
    NonemptyText,
)
from robo_orchard_sim.task_components.role_registry import TargetRef
from robo_orchard_sim.utils.generated_usd import read_generated_usd

_SUPPORTED_EMBODIMENTS = ("panda_droid", "dualarm_piperx")


class UnresolvedNode(Config):
    """Generation-only node, deliberately refusing final binding injection."""

    model_config = ConfigDict(extra="forbid")
    id: NonemptyText
    task_type: Literal["place_a2b", "affordance"]
    instruction: NonemptyText
    yaml: NonemptyText | None = None
    role_queries: dict[NonemptyText, TargetQuery]
    role_candidates: dict[NonemptyText, list[NonemptyText]] | None = None


class GenerationParams(Config):
    """Agent-authored decomposition preserving the complete user wording."""

    model_config = ConfigDict(extra="forbid")
    full_instruction: NonemptyText
    subtask_queue: list[UnresolvedNode] = Field(min_length=1)


class GenerationTask(Config):
    """Keep the ordinary task.params YAML envelope."""

    model_config = ConfigDict(extra="forbid")
    params: GenerationParams


class GenerationCandidate(Config):
    """Strict temporary compiler input, never a runtime task configuration."""

    model_config = ConfigDict(extra="forbid")
    scene: SceneConfig
    embodiment: EmbodimentConfig
    record: RecordConfig = Field(default_factory=RecordConfig)
    task: GenerationTask
    frames: dict[str, list[list[float]]] = Field(default_factory=dict)
    tolerance: GeometryTolerance = Field(default_factory=GeometryTolerance)

    @field_validator("embodiment")
    @classmethod
    def validate_embodiment(
        cls, embodiment: EmbodimentConfig
    ) -> EmbodimentConfig:
        """Reject robot types outside the composite generation support set."""
        if embodiment.type not in _SUPPORTED_EMBODIMENTS:
            supported_types = ", ".join(_SUPPORTED_EMBODIMENTS)
            raise ValueError(
                f"Unsupported composite embodiment {embodiment.type!r}; "
                f"supported types: {supported_types}"
            )
        return embodiment


def _center(bounds):
    return tuple(
        (lower + upper) * 0.5 for lower, upper in zip(*bounds, strict=True)
    )


def inspect_scene(usd_path, registry) -> dict:
    """Read per-instance and outcome-body geometry without simulation."""
    source = read_generated_usd(str(_resolve_path(usd_path)))
    instances = []
    for instance in source.instances:
        meta = registry.get_meta(instance.uuid)
        if (
            meta.spec_type != instance.spec_type
            or Path(meta.usd_path).resolve() != instance.usd_path
        ):
            raise ValueError(
                f"Source/registry identity mismatch: {instance.scene_name}"
            )
        attributes = {
            "color": sorted(meta.color or ()),
            "shape": sorted(meta.shape or ()),
            "material": sorted(meta.material or ()),
        }
        parts = []
        if meta.spec_type == "usd.articulation":
            metadata = load_articulation_metadata(
                meta.metadata_path, expected_uuid=meta.uuid
            )
            bodies = {body.name: body for body in instance.body_states}
            joints = {joint.name: joint for joint in instance.joint_states}
            for joint in metadata.joints:
                if (
                    joint.joint_name not in joints
                    or joint.outcome_link not in bodies
                ):
                    raise ValueError(
                        f"{instance.scene_name}/{joint.semantic_name}: "
                        "missing joint or outcome body"
                    )
                state = joints[joint.joint_name]
                body = bodies[joint.outcome_link]
                if body.bounds_world is None:
                    raise ValueError(
                        f"{instance.scene_name}/{joint.semantic_name}: "
                        "missing outcome geometry"
                    )
                for operation in joint.operations.values():
                    if not set(operation.effective_interaction_links).issubset(
                        bodies
                    ):
                        raise ValueError(
                            f"{instance.scene_name}/{joint.semantic_name}: "
                            "missing interaction body"
                        )
                parts.append(
                    {
                        "semantic_name": joint.semantic_name,
                        "joint_name": joint.joint_name,
                        "position": state.position,
                        "joint_kind": state.kind,
                        "joint_limits": state.limits,
                        "outcome_link": joint.outcome_link,
                        "kind": "drawer"
                        if "drawer"
                        in normalize_semantic_name(joint.semantic_name).split()
                        else None,
                        "center_world": _center(body.bounds_world),
                        "bounds_world": body.bounds_world,
                        "operations": sorted(joint.operations),
                        "operation_metadata": {
                            name: operation.to_dict(
                                mode="json", exclude_none=True
                            )
                            for name, operation in joint.operations.items()
                        },
                    }
                )
        instances.append(
            {
                "scene_name": instance.scene_name,
                "prim_path": instance.prim_path,
                "uuid": instance.uuid,
                "spec_type": instance.spec_type,
                "category": meta.category,
                "tags": sorted(meta.tags),
                "attributes": attributes,
                "center_world": instance.center_world,
                "bounds_world": instance.bounds_world,
                "parts": parts,
            }
        )
    return {
        "usd_path": str(source.usd_path),
        "instances": instances,
        "embodiments": sorted(_SUPPORTED_EMBODIMENTS),
        "frame": "world",
        "axes": {"front": "+X", "left": "+Y", "up": "+Z"},
        "distance_metric": "euclidean_3d",
        "tolerance": GeometryTolerance().to_dict(),
    }


def _target_candidates(inspection):
    candidates = []
    for instance in inspection["instances"]:
        shared = {
            "spec_type": instance["spec_type"],
            "category": instance["category"],
            "attributes": {
                name: frozenset(values)
                for name, values in instance["attributes"].items()
            },
        }
        candidates.append(
            TargetCandidate(
                target=TargetRef(instance["scene_name"]),
                center_world=instance["center_world"],
                **shared,
            )
        )
        for part in instance["parts"]:
            candidates.append(
                TargetCandidate(
                    target=TargetRef(
                        instance["scene_name"], part["semantic_name"]
                    ),
                    center_world=part["center_world"],
                    part_kind=part["kind"],
                    operations=frozenset(part["operations"]),
                    **shared,
                )
            )
    return candidates


def _normalize_instruction_text(text: str) -> str:
    """Collapse instruction whitespace into single spaces."""
    return " ".join(text.split())


def resolve_candidate(candidate_path, registry) -> dict:
    """Re-read geometry, bind queries, and validate original leaves."""
    path = _resolve_path(candidate_path)
    candidate = GenerationCandidate.model_validate(
        yaml.safe_load(path.read_text(encoding="utf-8"))
    )
    if (
        candidate.scene.type != "generated_usd"
        or "usd_path" not in candidate.scene.params
    ):
        raise ValueError(
            "Candidate requires generated_usd scene with usd_path"
        )
    source = _resolve_path(candidate.scene.params["usd_path"], path.parent)
    inspection = inspect_scene(source, registry)
    candidates = _target_candidates(inspection)
    previous = {}
    nodes = []
    seen = set()
    for node in candidate.task.params.subtask_queue:
        if node.id in seen:
            raise ValueError(f"Duplicate node ID: {node.id}")
        bindings = {}
        for role_id, query in node.role_queries.items():
            try:
                bindings[role_id] = resolve_target(
                    query,
                    candidates,
                    previous=previous,
                    frames=candidate.frames,
                    tolerance=candidate.tolerance,
                )
            except ValueError as error:
                raise ValueError(
                    f"{node.id}/{node.task_type}/{role_id}: {error}"
                ) from error
        previous.update(
            {
                (node.id, role_id): target
                for role_id, target in bindings.items()
            }
        )
        seen.add(node.id)
        compiled = node.to_dict(exclude={"role_queries"}, exclude_none=True)
        compiled["instruction"] = _normalize_instruction_text(node.instruction)
        compiled["role_bindings"] = {
            role_id: asdict(target) for role_id, target in bindings.items()
        }
        if node.yaml is not None:
            compiled["yaml"] = str(_resolve_path(node.yaml, path.parent))
        nodes.append(compiled)
    params = CompositeTaskParams(
        full_instruction=_normalize_instruction_text(
            candidate.task.params.full_instruction
        ),
        subtask_queue=nodes,
    )
    scene = candidate.scene.model_copy(deep=True)
    scene.params["usd_path"] = str(source)
    payload = {
        "scene": scene.to_dict(mode="json"),
        "embodiment": generation_embodiment(candidate.embodiment),
        "record": candidate.record.to_dict(mode="json"),
        "task": {"params": params.to_dict(mode="json", exclude_none=True)},
    }
    from robo_orchard_sim.benchmark.composite.definition import (
        CompositeTaskDefinition,
    )
    from robo_orchard_sim.benchmark.registry import _bootstrap_task_definitions

    _bootstrap_task_definitions()
    orchard = CompositeTaskDefinition.build_from_config(
        cfg=TaskDefinitionConfig.model_validate(payload),
        params=params,
        registry=registry,
        config_dir=path.parent,
    )
    orchard.to_isaac_env_cfg()
    return payload


def generation_embodiment(config: EmbodimentConfig) -> dict:
    """Apply the same robot defaults to native and composite tasks."""
    if config.type not in _SUPPORTED_EMBODIMENTS:
        raise ValueError(f"Unsupported generation embodiment: {config.type}")
    embodiment = config.to_dict(mode="json", exclude_none=True)
    defaults = {
        "initial_pos": [0.0, 0.0, 0.0],
        "init_joint_noise_std": 0.05,
    }
    if config.type == "dualarm_piperx":
        defaults.update(
            initial_pos=[0.0, 0.3, 0.0],
            init_joint_pos={
                "left_joint1": -0.319669,
                "left_joint2": 0.898663,
                "left_joint3": -1.405843,
                "left_joint4": 1.392390,
                "left_joint5": 0.030785,
                "left_joint6": 0.05,
                "left_joint7": 0.05,
                "left_joint8": -0.05,
                "right_joint1": 0.319669,
                "right_joint2": 0.898663,
                "right_joint3": -1.405843,
                "right_joint4": 1.392390,
                "right_joint5": 0.030785,
                "right_joint6": 0.05,
                "right_joint7": 0.05,
                "right_joint8": -0.05,
            },
        )
    for name, default in defaults.items():
        if name not in embodiment:
            embodiment[name] = embodiment["params"].pop(name, default)
    return embodiment


def generate_composite_task(candidate_path, output_path, registry) -> Path:
    """Publish exactly one YAML, exclusively and only after validation."""
    output = Path(output_path).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    payload = resolve_candidate(candidate_path, registry)
    text = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
    CompositeTaskParams.model_validate(yaml.safe_load(text)["task"]["params"])
    return publish_yaml(output, text)


def publish_yaml(output: Path, text: str) -> Path:
    """Create a new validated YAML exclusively and remove partial writes."""
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = output.open("x", encoding="utf-8")
    try:
        with stream:
            stream.write(text)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return output
