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

"""Capture deadlines and renderer callback failures are observable."""

import ctypes
from types import SimpleNamespace

import omni.kit.app
import pytest
from PIL import Image

from robo_orchard_sim.ext.sim.viewports import ViewportCamera
from robo_orchard_sim.scene_generation.runtime.scene_builder import (
    simulation_stage,
)
from robo_orchard_sim.scene_generation.runtime.settling import (
    capture_screenshot,
)


@pytest.fixture
def stopped_viewport(app, tabletop):
    with simulation_stage(app, scene=tabletop, device="cpu") as (
        _,
        simulation,
        scene,
    ):
        simulation.reset()
        simulation.stop()
        camera = ViewportCamera()
        previous_updates = camera.updates_enabled
        camera.updates_enabled = False
        try:
            yield simulation, scene.get_viewer_cfg(), camera
        finally:
            camera.updates_enabled = previous_updates


@pytest.fixture
def renderer_capture(monkeypatch):
    delivery = SimpleNamespace(
        delay_updates=0,
        drop=False,
        invalid_shape=False,
    )

    def schedule_capture(viewport, callback):
        if delivery.drop:
            return object()
        pixels = (ctypes.c_ubyte * 16)(*([255, 0, 0, 255] * 4))
        new_capsule = ctypes.pythonapi.PyCapsule_New
        new_capsule.restype = ctypes.py_object
        new_capsule.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
        ]
        capsule = new_capsule(ctypes.addressof(pixels), None, None)
        width = 3 if delivery.invalid_shape else 2
        remaining_updates = delivery.delay_updates
        completed = False

        def on_update(event):
            nonlocal remaining_updates, completed
            if completed:
                return
            if remaining_updates:
                remaining_updates -= 1
                return
            completed = True
            callback(capsule, 16, width, 2, None)

        subscription = (
            omni.kit.app.get_app()
            .get_update_event_stream()
            .create_subscription_to_pop(on_update)
        )
        return subscription, pixels, capsule

    monkeypatch.setattr(
        "omni.kit.viewport.utility.capture_viewport_to_buffer",
        schedule_capture,
    )
    return delivery


def test_capture_screenshot_delayed_renderer_callback_saves_png(
    app, stopped_viewport, renderer_capture, tmp_path
):
    simulation, viewer, camera = stopped_viewport
    renderer_capture.delay_updates = 140
    screenshot = tmp_path / "delayed.png"

    capture_screenshot(app, simulation, screenshot, viewer)

    with Image.open(screenshot) as image:
        assert (image.format, image.size, image.getpixel((0, 0))) == (
            "PNG",
            (2, 2),
            (255, 0, 0, 255),
        )
    assert camera.updates_enabled is False


def test_capture_screenshot_missing_callback_reports_timeout_diagnostics(
    app, stopped_viewport, renderer_capture, tmp_path
):
    simulation, viewer, camera = stopped_viewport
    renderer_capture.drop = True
    screenshot = tmp_path / "missing.png"

    with pytest.raises(TimeoutError) as failure:
        capture_screenshot(app, simulation, screenshot, viewer, timeout=0.05)

    message = str(failure.value)
    assert all(
        detail in message
        for detail in (
            str(screenshot),
            "elapsed=",
            "timeout=0.05s",
            "updates=",
            "render_mode=",
            "viewport_updates_enabled=True",
            "resolution=",
        )
    )
    assert (screenshot.exists(), camera.updates_enabled) == (False, False)


def test_capture_screenshot_invalid_renderer_buffer_reports_callback_failure(
    app, stopped_viewport, renderer_capture, tmp_path
):
    simulation, viewer, camera = stopped_viewport
    renderer_capture.invalid_shape = True
    screenshot = tmp_path / "invalid.png"

    with pytest.raises(RuntimeError, match="Viewport capture callback failed"):
        capture_screenshot(app, simulation, screenshot, viewer)

    assert (screenshot.exists(), camera.updates_enabled) == (False, False)
