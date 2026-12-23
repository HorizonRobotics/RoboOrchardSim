# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.

"""Validate and publish reviewed task candidates without a task index."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml
from pydantic import BaseModel

from robo_orchard_sim.asset_manager.resolver.asset_resolver import (
    AssetResolver,
)
from robo_orchard_sim.benchmark import build_task
from robo_orchard_sim.benchmark.base import (
    EmbodimentConfig,
    RecordConfig,
    SceneConfig,
)
from robo_orchard_sim.benchmark.composite.config import _resolve_path
from robo_orchard_sim.benchmark.composite.generation import (
    generate_composite_task,
    generation_embodiment,
    inspect_scene,
    publish_yaml,
    resolve_candidate,
)
from robo_orchard_sim.task_generation.native_queries import (
    resolve_native_params,
)


class NativeTask(BaseModel, extra="forbid"):
    params: dict


class NativeCandidate(BaseModel, extra="forbid"):
    """Generation-only envelope; task type comes from the caller."""

    scene: SceneConfig
    embodiment: EmbodimentConfig
    record: RecordConfig | None = None
    task: NativeTask


def check_generation_paths(*paths: str | Path) -> None:
    """Reject task indexes, including aliases, before reading or writing."""
    for path in paths:
        for name in (Path(path).name, _resolve_path(path).name):
            if name.lower() in {"task_index.yaml", "task_index.yml"}:
                raise ValueError(
                    "Task indexes are not generation inputs or outputs"
                )


def resolve_task(task_type: str, candidate_path, registry) -> dict:
    """Resolve the current source and assemble a config without an episode."""
    check_generation_paths(candidate_path)
    if task_type == "composite":
        return resolve_candidate(candidate_path, registry)
    path = _resolve_path(candidate_path)
    candidate = NativeCandidate.model_validate(
        yaml.safe_load(path.read_text(encoding="utf-8"))
    )
    scene = candidate.scene
    usd_path = scene.params.get("usd_path")
    if (
        scene.type != "generated_usd"
        or not isinstance(usd_path, str)
        or not usd_path.strip()
    ):
        raise ValueError("Expected generated_usd scene with usd_path")
    embodiment = generation_embodiment(candidate.embodiment)
    scene.params["usd_path"] = str(_resolve_path(usd_path, path.parent))
    evidence = inspect_scene(scene.params["usd_path"], registry)
    params = resolve_native_params(
        task_type, candidate.task.params, evidence["instances"]
    )
    payload = {
        "scene": scene.to_dict(mode="json"),
        "embodiment": embodiment,
        "task": {"params": params},
    }
    if candidate.record is not None:
        payload["record"] = candidate.record.to_dict(mode="json")
    scratch = Path(__file__).resolve().parents[2] / ".tmp"
    scratch.mkdir(exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=scratch, suffix=".yaml"
    ) as stream:
        yaml.safe_dump(payload, stream, allow_unicode=True, sort_keys=False)
        stream.flush()
        orchard = build_task(
            task_type,
            resolver=AssetResolver(registry),
            config_path=stream.name,
        )
        orchard.to_isaac_env_cfg()
    return payload


def generate_task(
    task_type: str, candidate_path, output_path, registry
) -> Path:
    """Revalidate from source and publish one new task, never a preview."""
    check_generation_paths(candidate_path, output_path)
    if task_type == "composite":
        return generate_composite_task(candidate_path, output_path, registry)
    output = Path(output_path).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    payload = resolve_task(task_type, candidate_path, registry)
    return publish_yaml(
        output, yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
    )
