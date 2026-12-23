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

"""Minimal caller-owned application entry points for standalone USD scenes."""

from __future__ import annotations
import os
import sys
from pathlib import Path
from time import perf_counter


def check_run_outputs(output, *, screenshot=None, source=None):
    """Reject existing destinations and canonical path conflicts."""
    from robo_orchard_sim.scene_generation.runtime.scene_builder import (
        check_output,
    )

    output = Path(output).expanduser().absolute()
    screenshot = (
        Path(screenshot).expanduser().absolute()
        if screenshot is not None
        else None
    )
    destinations = [output]
    if screenshot is not None:
        destinations.append(screenshot)
    canonical = [path.resolve() for path in destinations]
    if len(set(canonical)) != len(canonical):
        raise ValueError("Scene and screenshot output paths conflict")
    if source is not None and Path(source).expanduser().resolve() in canonical:
        raise ValueError("Output paths conflict with the input source")
    output = check_output(output)
    if screenshot is not None and (
        screenshot.exists() or screenshot.is_symlink()
    ):
        raise FileExistsError(screenshot)
    return output.resolve(), (
        screenshot.resolve() if screenshot is not None else None
    )


def generate_scene(
    app, registry, request, output, *, device="cuda:0", scene=None
):
    """Solve selected instances on a caller-selected or default scene."""
    from robo_orchard_sim.scene_generation.runtime.scene_builder import (
        build_scene,
    )

    return build_scene(
        app, registry, request, output, device=device, scene=scene
    )


def settle_scene(
    app,
    scene,
    output,
    *,
    num_steps=300,
    screenshot=None,
    screenshot_timeout=30.0,
    replace=False,
    device="cuda:0",
):
    """Load, settle, persist and optionally capture an existing USD.

    screenshot_timeout limits viewport callback waiting in seconds, with a
    default of 30. It does not interrupt a blocking renderer call.
    """
    from robo_orchard_sim.scene_generation.runtime.settling import (
        settle_scene as settle,
    )

    return settle(
        app,
        scene,
        output,
        num_steps,
        screenshot=screenshot,
        screenshot_timeout=screenshot_timeout,
        replace=replace,
        device=device,
    )


class SceneRunError(RuntimeError):
    """Expose the failed phase and completed timing diagnostics."""

    def __init__(self, phase, work_dir, timings_seconds, cause):
        super().__init__(f"{phase}: {cause}")
        self.phase = phase
        self.work_dir = work_dir
        self.timings_seconds = dict(timings_seconds)


def report_phase(phase, work_dir):
    """Emit process identity and task location before a runtime phase."""
    print(
        f"scenegen phase={phase} pid={os.getpid()} work_dir={work_dir}",
        file=sys.stderr,
        flush=True,
    )


def run_scene(
    app,
    registry,
    request,
    output,
    *,
    work_dir,
    num_steps=300,
    screenshot=None,
    screenshot_timeout=30.0,
    device="cuda:0",
    scene=None,
):
    """Generate and settle using one externally owned application.

    screenshot_timeout limits viewport callback waiting in seconds, with a
    default of 30. It does not interrupt a blocking renderer call.
    """
    from robo_orchard_sim.scene_generation.runtime.scene_builder import (
        check_output,
    )

    work_dir = Path(work_dir).expanduser().absolute()
    timings = {}
    phase = "precheck"
    started = perf_counter()
    try:
        if app is None:
            raise RuntimeError("A running Isaac application is required")
        if num_steps <= 0:
            raise ValueError("Physics num_steps must be positive")
        source = work_dir / "solved.usda"
        output, screenshot = check_run_outputs(
            output, screenshot=screenshot, source=source
        )
        source = check_output(source)
        work_dir.mkdir(parents=True, exist_ok=True)
        phase = "generate"
        started = perf_counter()
        report_phase(phase, work_dir)
        generate_scene(
            app, registry, request, source, device=device, scene=scene
        )
        timings[phase] = perf_counter() - started
        phase = "settle_and_capture"
        started = perf_counter()
        report_phase(phase, work_dir)
        settle_scene(
            app,
            source,
            output,
            num_steps=num_steps,
            screenshot=screenshot,
            screenshot_timeout=screenshot_timeout,
            device=device,
        )
        timings[phase] = perf_counter() - started
    except Exception as error:
        timings[phase] = perf_counter() - started
        raise SceneRunError(phase, work_dir, timings, error) from error
    return {
        "scene": str(output),
        "placement_solved": True,
        "settled": True,
        "screenshot": str(screenshot) if screenshot is not None else None,
        "work_dir": str(work_dir),
        "timings_seconds": timings,
    }
