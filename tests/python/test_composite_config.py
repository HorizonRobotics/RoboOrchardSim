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

"""Composite configuration and simulator-free command entry points."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from robo_orchard_sim.orchard_env.task_templates.composite_params import (
    CompositeTaskParams,
)
from robo_orchard_sim.task_components.role_registry import TargetRef


@pytest.fixture
def composite_payload():
    return {
        "full_instruction": "put banana in plate, then open the drawer",
        "subtask_queue": [
            {
                "id": "banana_to_plate",
                "task_type": "place_a2b",
                "instruction": "put banana in plate",
                "role_bindings": {
                    "pick": {"scene_name": "objects/banana"},
                    "place": {"scene_name": "objects/plate"},
                },
            }
        ],
    }


def test_composite_config_instructions_preserve_original_text(
    composite_payload,
):
    original = "  put banana in plate, then open the drawer  "
    subtask = "  put banana in plate  "
    composite_payload["full_instruction"] = original
    composite_payload["subtask_queue"][0]["instruction"] = subtask
    params = CompositeTaskParams.model_validate(composite_payload)
    assert (params.full_instruction, params.subtask_queue[0].instruction) == (
        original,
        subtask,
    )


def test_composite_config_legacy_instruction_mode_raises_validation_error(
    composite_payload,
):
    composite_payload["instruction_mode"] = "full"
    with pytest.raises(ValidationError, match="instruction_mode"):
        CompositeTaskParams.model_validate(composite_payload)


@pytest.mark.parametrize("targets", [[], [{"scene_name": "objects/banana"}]])
def test_composite_config_role_target_list_raises_validation_error(
    composite_payload, targets
):
    composite_payload["subtask_queue"][0]["role_bindings"]["pick"] = targets
    with pytest.raises(ValidationError):
        CompositeTaskParams.model_validate(composite_payload)


@pytest.mark.parametrize("field", ["full_instruction", "id", "instruction"])
def test_composite_config_blank_required_text_raises_validation_error(
    composite_payload, field
):
    payload = (
        composite_payload
        if field == "full_instruction"
        else composite_payload["subtask_queue"][0]
    )
    payload[field] = " \t\n"
    with pytest.raises(ValidationError):
        CompositeTaskParams.model_validate(composite_payload)


def test_composite_config_empty_queue_raises_validation_error(
    composite_payload,
):
    composite_payload["subtask_queue"] = []
    with pytest.raises(ValidationError):
        CompositeTaskParams.model_validate(composite_payload)


def test_composite_config_duplicate_node_ids_raises_validation_error(
    composite_payload,
):
    composite_payload["subtask_queue"] *= 2
    with pytest.raises(ValidationError, match="duplicate"):
        CompositeTaskParams.model_validate(composite_payload)


@pytest.mark.parametrize("task_type", ["composite", "spatial_pick"])
def test_composite_config_unsupported_leaf_raises_validation_error(
    composite_payload, task_type
):
    composite_payload["subtask_queue"][0]["task_type"] = task_type
    with pytest.raises(ValidationError):
        CompositeTaskParams.model_validate(composite_payload)


def test_composite_config_unknown_instruction_mode_raises_validation_error(
    composite_payload,
):
    composite_payload["instruction_mode"] = "round"
    with pytest.raises(ValidationError):
        CompositeTaskParams.model_validate(composite_payload)


@pytest.mark.parametrize("location", ["params", "node"])
def test_composite_config_unresolved_query_raises_validation_error(
    composite_payload, location
):
    payload = (
        composite_payload
        if location == "params"
        else composite_payload["subtask_queue"][0]
    )
    payload["role_queries"] = {"pick": {"category": "banana"}}
    with pytest.raises(ValidationError):
        CompositeTaskParams.model_validate(composite_payload)


@pytest.mark.parametrize("operation", [None, "open", "close"])
def test_composite_config_drawer_role_preserves_optional_operation(
    composite_payload, operation
):
    target = TargetRef("objects/drawer", "upper drawer", operation)
    composite_payload["subtask_queue"][0]["role_bindings"]["place"] = target
    params = CompositeTaskParams.model_validate(composite_payload)
    assert params.subtask_queue[0].role_bindings["place"] == target


def test_composite_loader_environment_paths_expand_from_config_directory(
    tmp_path, monkeypatch, composite_payload
):
    from robo_orchard_sim.benchmark.composite.config import (
        load_composite_params,
    )

    config = tmp_path / "composite.yaml"
    monkeypatch.setenv("COMPOSITE_CONFIG_PATH", str(config))
    monkeypatch.setenv("COMPOSITE_LEAF_PATH", "leaves/place.yaml")
    composite_payload["subtask_queue"][0]["yaml"] = "$COMPOSITE_LEAF_PATH"
    config.write_text(
        yaml.safe_dump({"task": {"params": composite_payload}}),
        encoding="utf-8",
    )
    params = load_composite_params("$COMPOSITE_CONFIG_PATH")
    assert params.subtask_queue[0].yaml == str(tmp_path / "leaves/place.yaml")


def test_composite_loader_undefined_environment_raises_value_error(
    tmp_path, monkeypatch, composite_payload
):
    from robo_orchard_sim.benchmark.composite.config import (
        load_composite_params,
    )

    monkeypatch.delenv("COMPOSITE_UNDEFINED_PATH", raising=False)
    composite_payload["subtask_queue"][0]["yaml"] = (
        "${COMPOSITE_UNDEFINED_PATH}/place.yaml"
    )
    config = tmp_path / "composite.yaml"
    config.write_text(
        yaml.safe_dump({"task": {"params": composite_payload}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="environment"):
        load_composite_params(config)


@pytest.mark.parametrize("payload", [{}, {"task": {"params": []}}])
def test_composite_loader_invalid_yaml_structure_raises_value_error(
    tmp_path, payload
):
    from robo_orchard_sim.benchmark.composite.config import (
        load_composite_params,
    )

    config = tmp_path / "composite.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="task.params"):
        load_composite_params(config)


def test_composite_loader_without_simulator_reads_queue(
    tmp_path, composite_payload
):
    config = tmp_path / "composite.yaml"
    config.write_text(
        yaml.safe_dump({"task": {"params": composite_payload}}),
        encoding="utf-8",
    )
    script = """
import importlib.abc
import sys

class DenySimulatorImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {
            "isaacsim", "isaaclab", "omni", "pxr", "mcap", "mcap_protobuf"
        }:
            raise ImportError(f"Runtime import is forbidden: {fullname}")
        if fullname.startswith("robo_orchard_sim.benchmark.manipulation"):
            raise ImportError(f"Registry bootstrap is forbidden: {fullname}")

sys.meta_path.insert(0, DenySimulatorImports())
from robo_orchard_sim.benchmark.composite.config import load_composite_params
print(len(load_composite_params(sys.argv[1]).subtask_queue))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(config)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert (result.returncode, result.stdout.strip()) == (0, "1"), (
        result.stderr
    )


def test_composite_cli_help_exposes_fixed_operations_without_isaac():
    script = Path(__file__).resolve().parents[2] / (
        "examples/manipulation-app/scripts/generate_composite_task.py"
    )
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert all(
        operation in result.stdout
        for operation in ("inspect", "resolve", "generate")
    )
