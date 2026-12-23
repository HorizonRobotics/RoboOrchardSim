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

"""Read final composite parameters without building tasks or opening USD."""

from __future__ import annotations
import os
import re
from pathlib import Path

import yaml

from robo_orchard_sim.orchard_env.task_templates.composite_params import (
    CompositeTaskParams,
)

__all__ = ["load_composite_params"]

_ENVIRONMENT_REFERENCE = re.compile(r"\$(?:[A-Za-z_]\w*|\{[^}]*\})")


def _resolve_path(value: str | Path, base: Path | None = None) -> Path:
    expanded = os.path.expandvars(str(value))
    if _ENVIRONMENT_REFERENCE.search(expanded):
        raise ValueError(f"Unresolved environment variable in path: {value}")
    path = Path(expanded).expanduser()
    if base is not None and not path.is_absolute():
        path = base / path
    return path.resolve()


def load_composite_params(config_path: str | Path) -> CompositeTaskParams:
    """Validate task.params and resolve leaf YAML paths against its file."""
    path = _resolve_path(config_path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    task = payload.get("task") if isinstance(payload, dict) else None
    params = task.get("params") if isinstance(task, dict) else None
    if not isinstance(params, dict):
        raise ValueError(f"{path}: task.params must be a mapping")
    parsed = CompositeTaskParams.model_validate(params)
    nodes = [
        node.model_copy(
            update={"yaml": str(_resolve_path(node.yaml, path.parent))}
        )
        if node.yaml is not None
        else node
        for node in parsed.subtask_queue
    ]
    return parsed.model_copy(update={"subtask_queue": nodes})
