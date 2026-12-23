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

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from robo_orchard_sim.benchmark.composite.config import _resolve_path
from robo_orchard_sim.pipeline.evaluator.base import (
    resolve_effective_rounds,
    validate_subtask_config,
)
from robo_orchard_sim.utils.yaml import load_yaml_mapping


@dataclass(frozen=True)
class TaskIndex:
    """One typed index retaining original entry paths and overrides."""

    path: Path
    usd_path: Path | None
    configs: tuple[dict[str, Any], ...]
    task_type: str = "composite"


def source_usda(config_path: str | Path) -> Path:
    """Resolve a generated scene source without importing Isaac or USD."""
    path = _resolve_path(config_path)
    if not path.is_file():
        raise ValueError(f"Missing task YAML file: {path}")
    payload = load_yaml_mapping(path)
    scene = payload.get("scene")
    if not isinstance(scene, dict) or scene.get("type") != "generated_usd":
        raise ValueError(f"{path}: scene must be generated_usd")
    params = scene.get("params")
    value = params.get("usd_path") if isinstance(params, dict) else None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: scene.params.usd_path is required")
    source = _resolve_path(value, path.parent)
    if not source.is_file():
        raise ValueError(f"Missing USDA file: {source}")
    return source


def validate_index_entry(
    entry: Any, index_path: Path, *, task_type: str = "composite"
) -> Path:
    """Validate an indexed config, including composite queue budgets."""
    if not isinstance(entry, dict):
        raise ValueError(f"{index_path}: config must be a mapping")
    allowed = {"yaml", "max_steps", "subtask_max_steps", "num_rounds"}
    unknown = set(entry) - allowed
    if unknown:
        raise ValueError(
            f"{index_path}: unknown config fields {sorted(map(str, unknown))}"
        )
    value = entry.get("yaml")
    if not isinstance(value, str) or not value:
        raise ValueError(f"{index_path}: config yaml is required")
    path = _resolve_path(value, index_path.parent)
    if task_type == "composite":
        source_usda(path)
        rounds = resolve_effective_rounds(
            task_name=task_type,
            task_config_path=str(path),
            supplied="num_rounds" in entry,
            num_rounds=entry.get("num_rounds"),
        )
        validate_subtask_config(
            num_rounds=rounds,
            subtask_max_steps=entry.get("subtask_max_steps"),
            swap_enabled=False,
            allow_single_subtask_budget=True,
        )
    elif not path.is_file():
        raise ValueError(f"Missing task YAML file: {path}")
    if "max_steps" in entry:
        if type(entry["max_steps"]) is not int or entry["max_steps"] < 1:
            raise ValueError(f"{index_path}: max_steps must be positive")
    return path


def load_task_index(index_path: str | Path) -> TaskIndex:
    """Read unique task paths, requiring a shared USDA for composite."""
    path = _resolve_path(index_path)
    raw = load_yaml_mapping(path)
    if set(raw) != {"task_type", "configs"}:
        raise ValueError(f"{path}: invalid task index fields")
    task_type = raw["task_type"]
    if not isinstance(task_type, str) or not task_type.strip():
        raise ValueError(f"{path}: task_type must be a nonempty string")
    configs = raw["configs"]
    if not isinstance(configs, list) or not configs:
        raise ValueError(f"{path}: configs must be a nonempty list")
    usd_path = None
    seen = set()
    for entry in configs:
        config = validate_index_entry(entry, path, task_type=task_type)
        if config in seen:
            raise ValueError(f"{path}: duplicate config path {config}")
        seen.add(config)
        if task_type == "composite":
            source = source_usda(config)
            if usd_path is not None and source != usd_path:
                raise ValueError(
                    f"{path}: all configs must reference the same USDA"
                )
            usd_path = source
    return TaskIndex(
        path=path,
        usd_path=usd_path,
        configs=tuple(dict(entry) for entry in configs),
        task_type=task_type,
    )


def preflight_task_index(index_path: str | Path, usd_path: str | Path) -> Path:
    """Check shared output and existing source before compiling tasks."""
    path = _resolve_path(index_path)
    source = _resolve_path(usd_path)
    if not source.is_file():
        raise ValueError(f"Missing USDA file: {source}")
    if path.exists():
        existing = load_task_index(path)
        if existing.task_type != "composite":
            raise ValueError(f"{path}: cannot append to a non-composite index")
        if existing.usd_path != source:
            raise ValueError(f"{path}: index belongs to another USDA")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(path.parent, os.W_OK):
        raise PermissionError(f"Index directory is not writable: {path}")
    if path.exists() and not os.access(path, os.W_OK):
        raise PermissionError(f"Index is not writable: {path}")
    return path


def append_task_index(index_path: str | Path, task_yaml: str | Path) -> Path:
    """Append one generated config without changing old entries or tasks."""
    task_path = _resolve_path(task_yaml)
    source = source_usda(task_path)
    path = preflight_task_index(index_path, source)
    existing = load_task_index(path) if path.exists() else None
    configs = [dict(entry) for entry in existing.configs] if existing else []
    if any(
        _resolve_path(entry["yaml"], path.parent) == task_path
        for entry in configs
    ):
        return path
    entry = {"yaml": os.path.relpath(task_path, path.parent)}
    validate_index_entry(entry, path)
    configs.append(entry)
    payload = {
        "task_type": "composite",
        "configs": configs,
    }
    scratch = Path(__file__).resolve().parents[3] / ".tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=scratch, delete=False
    ) as stream:
        temporary_path = Path(stream.name)
        try:
            stream.write(
                yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
            )
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path
