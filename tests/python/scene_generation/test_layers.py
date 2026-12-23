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

"""Public imports remain independent of simulator and task infrastructure."""

import subprocess
import sys
import textwrap

import pytest


def test_core_without_runtime_dependencies_solves_layout():
    script = textwrap.dedent(
        """\
        import importlib.abc
        import sys

        class RuntimeImportGuard(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                forbidden = (
                    "pxr", "omni", "isaacsim", "isaaclab", "torch",
                    "robo_orchard_sim.asset_manager",
                    "robo_orchard_sim.orchard_env",
                    "robo_orchard_sim.ext",
                    "robo_orchard_sim.pipeline",
                    "robo_orchard_sim.launcher",
                    "robo_orchard_sim.benchmark",
                    "robo_orchard_sim.task_components",
                    "robo_orchard_sim.scene_generation.runtime",
                )
                if any(
                    fullname == prefix or fullname.startswith(prefix + ".")
                    for prefix in forbidden
                ):
                    raise ImportError(
                        "Forbidden algorithm dependency: " + fullname
                    )

        sys.meta_path.insert(0, RuntimeImportGuard())
        from robo_orchard_sim.scene_generation.core import (
            FeedbackSystem, PhysicalSolver, SpatialSolver,
        )
        from robo_orchard_sim.scene_generation.core.solver import (
            Bounds, root_pose, solve_layout,
        )

        states = solve_layout(
            {"cup": (0.1, 0.1, 0.1)},
            [{"type": "place-on-base", "object": "cup",
              "x": 0.0, "y": 0.0, "yaw": 0.0}],
            (-0.5, 0.5, -0.5, 0.5),
        )
        print(states["cup"].is_placed)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "True"


@pytest.mark.parametrize("command", ["query", "generate", "settle", "run"])
def test_runtime_cli_help_without_simulator_returns_usage(command):
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from robo_orchard_sim.scene_generation.runtime.cli import main; "
            "main()",
            command,
            "--help",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout


def test_runtime_validation_without_application_reports_not_executed():
    from robo_orchard_sim.scene_generation.runtime.settling import (
        validate_scene,
    )

    success, diagnostics = validate_scene(None, "absent.usda")
    assert not success
    assert "error" in diagnostics
