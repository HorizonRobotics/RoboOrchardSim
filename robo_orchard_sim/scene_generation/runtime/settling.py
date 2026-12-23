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

"""Upstream simulation/displacement checking, with USD state saving."""

from __future__ import annotations
from copy import copy
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from robo_orchard_sim.asset_manager.registry.types import (
    ARTICULATION_SPEC_TYPE,
)
from robo_orchard_sim.scene_generation.runtime.scene_builder import (
    author_asset_state,
    capture_asset_state,
    check_settle_outputs,
    save_stage,
    simulation_stage,
    validate_generated_placement,
)


def load_models(stage):
    """Attach typed models without respawning or locking joints."""
    from robo_orchard_sim.ext.models.assets.articulation import ArticulationCfg
    from robo_orchard_sim.ext.models.assets.rigid_object import RigidObjectCfg

    models = []
    for prim in stage.Traverse():
        identity = prim.GetCustomDataByKey("sceneGeneration")
        if not identity:
            continue
        articulated = identity["spec_type"] == ARTICULATION_SPEC_TYPE
        path = str(prim.GetPath()) + "/Asset"
        cfg = (
            ArticulationCfg(prim_path=path, spawn=None, actuators={})
            if articulated
            else RigidObjectCfg(prim_path=path, spawn=None)
        )
        models.append((cfg.class_type(cfg), articulated))
    if not models:
        raise ValueError(
            "No scene objects found; physics validation was not executed"
        )
    return models


def capture_screenshot(
    app, simulation, path, viewer, *, replace=False, timeout=30.0
):
    """Capture the viewport with a positive, finite wait timeout in seconds.

    Render updates do not advance physics. The monotonic deadline bounds
    waiting for the callback, not renderer initialization or a blocking
    render call. Conversion failures retain their original exception cause.
    """
    from PIL import Image

    from robo_orchard_sim.ext.sim.viewports import ViewportCamera

    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("Screenshot timeout must be a positive finite value")
    path = Path(path).expanduser().absolute()
    if not replace and (path.exists() or path.is_symlink()):
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    camera = ViewportCamera()
    camera.set_position_world(viewer.eye, rotate=False)
    camera.set_look_target_world(viewer.lookat, rotate=True)
    captured = []
    errors = []
    accepting = True

    def save_image(image):
        if accepting:
            captured.append(image.cpu().numpy().copy())

    def save_error(error):
        if accepting:
            errors.append(error)

    def diagnostics():
        return (
            f"path={path}, elapsed={perf_counter() - started:.3f}s, "
            f"timeout={timeout:g}s, updates={updates}, "
            f"render_mode={simulation.render_mode.name}, "
            f"viewport_updates_enabled={camera.updates_enabled}, "
            f"resolution={camera.resolution}"
        )

    previous_updates = camera.updates_enabled
    capture = None
    try:
        camera.updates_enabled = True
        for _ in range(8):
            simulation.render()
        started = perf_counter()
        deadline = started + timeout
        updates = 0
        capture = camera.capture_viewport_to_buffer(
            save_image, on_error_fn=save_error
        )
        while not captured and not errors:
            if perf_counter() >= deadline:
                raise TimeoutError(
                    f"Viewport capture timed out: {diagnostics()}"
                )
            if not app.is_running():
                raise RuntimeError(
                    "Isaac application stopped during capture: "
                    f"{diagnostics()}"
                )
            simulation.render()
            updates += 1
        if errors:
            error = errors[0]
            raise RuntimeError(
                f"Viewport capture callback failed: {error}; {diagnostics()}"
            ) from error
    finally:
        accepting = False
        camera.updates_enabled = previous_updates
        del capture
    image = Image.fromarray(captured[0])
    with path.open("wb" if replace else "xb") as stream:
        image.save(stream, format="PNG")
    return path


def run_physics(
    app,
    source,
    num_steps,
    *,
    device,
    output=None,
    screenshot=None,
    screenshot_timeout=30.0,
    replace=False,
):
    """Step, snapshot links/joints, then persist after stopping."""
    if app is None:
        raise RuntimeError("Physics was not executed: no simulation app")
    if num_steps <= 0:
        raise ValueError("Physics num_steps must be positive")
    source, output, screenshot = check_settle_outputs(
        source, output, screenshot=screenshot, replace=replace
    )
    with simulation_stage(app, device=device, scene_path=source) as (
        stage,
        simulation,
        scene,
    ):
        models = load_models(stage)
        simulation.reset()
        before = [
            capture_asset_state(stage, model, articulated=articulated)
            for model, articulated in models
        ]
        for _ in range(num_steps):
            simulation.step(render=False)
            for model, _ in models:
                model.update(simulation.get_physics_dt())
        after = [
            capture_asset_state(stage, model, articulated=articulated)
            for model, articulated in models
        ]
        simulation.stop()
        author_asset_state(stage, after)
        validate_generated_placement(stage)
        if screenshot is not None:
            viewer = copy(scene.get_viewer_cfg())
            viewer.eye = (-1.2, 2.0, 1.4)
            capture_screenshot(
                app,
                simulation,
                screenshot,
                viewer,
                timeout=screenshot_timeout,
            )
        if output is not None:
            save_stage(stage, output, replace=replace and output == source)
        return before, after


def settle_scene(
    app,
    scene_path,
    output_path,
    num_steps=300,
    *,
    screenshot=None,
    screenshot_timeout=30.0,
    replace=False,
    device="cuda:0",
):
    """Settle and save actual rigid/articulated state, not a pass marker."""
    run_physics(
        app,
        scene_path,
        num_steps,
        device=device,
        output=output_path,
        screenshot=screenshot,
        screenshot_timeout=screenshot_timeout,
        replace=replace,
    )
    return Path(output_path).expanduser().absolute()


def validate_scene(
    app,
    scene_path,
    num_steps=300,
    stability_threshold=0.02,
    *,
    device="cuda:0",
):
    """Apply the upstream displacement criterion only if physics ran."""
    try:
        before, after = run_physics(app, scene_path, num_steps, device=device)
        initial = {
            path: np.array(pose[:3])
            for bodies, _ in before
            for path, pose in bodies
        }
        final = {
            path: np.array(pose[:3])
            for bodies, _ in after
            for path, pose in bodies
        }
        if not initial or initial.keys() != final.keys():
            raise RuntimeError("No matching physical objects were tracked")
        unstable = []
        maximum = 0.0
        for path, position in initial.items():
            displacement = float(np.linalg.norm(final[path] - position))
            maximum = max(maximum, displacement)
            if displacement > stability_threshold:
                unstable.append(
                    {
                        "object": path,
                        "displacement": displacement,
                        "initial": position.tolist(),
                        "final": final[path].tolist(),
                    }
                )
        return not unstable, {
            "stable": not unstable,
            "num_objects": len(initial),
            "unstable_objects": unstable,
            "max_displacement": maximum,
        }
    except Exception as error:
        return False, {"error": str(error)}
