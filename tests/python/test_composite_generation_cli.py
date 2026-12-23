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

import importlib.util
import json
from pathlib import Path

import pytest
import yaml


@pytest.mark.parametrize("command", ["inspect", "resolve", "generate"])
def test_generation_cli_invalid_index_returns_error_before_runtime(
    tmp_path, capsys, command
):
    root = Path(__file__).resolve().parents[2]
    script = (
        root / "examples/manipulation-app/scripts/generate_composite_task.py"
    )
    spec = importlib.util.spec_from_file_location(
        "generation_index_cli", script
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "scene.usda"
    source.touch()
    index = tmp_path / "task_index.yaml"
    index.write_text("configs: []", encoding="utf-8")
    candidate = tmp_path / "candidate.yaml"
    candidate.write_text(
        yaml.safe_dump(
            {
                "scene": {
                    "type": "generated_usd",
                    "params": {"usd_path": str(source)},
                }
            }
        ),
        encoding="utf-8",
    )
    output = root / ".tmp" / "composite-cli-test" / "inspection.json"
    result = module.main(
        [
            command,
            "--usd" if command == "inspect" else "--candidate",
            str(source if command == "inspect" else candidate),
            "--asset-root",
            str(tmp_path),
            "--task-index",
            str(index),
            "--output",
            str(output),
        ]
    )
    error = json.loads(capsys.readouterr().err)
    assert (
        result,
        error["error"],
        "invalid task index fields" in error["message"],
    ) == (1, "ValueError", True)
