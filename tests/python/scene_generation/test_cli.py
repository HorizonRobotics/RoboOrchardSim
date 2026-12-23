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

"""Minimal CLI surface, file protection and actionable input failures."""

import sys
from types import SimpleNamespace

import pytest

from robo_orchard_sim.asset_manager.registry.build_index import (
    build_asset_index,
)
from robo_orchard_sim.scene_generation.runtime.cli import build_parser, main
from robo_orchard_sim.scene_generation.runtime.runner import check_run_outputs


def test_cli_settle_replace_requires_explicit_flag():
    arguments = build_parser().parse_args(["settle", "--scene", "scene.usda"])
    assert not arguments.replace


@pytest.mark.parametrize("command", ["run", "settle"])
def test_cli_screenshot_timeout_explicit_value_is_parsed(command):
    arguments = (
        ["run", "request.yaml", "--output", "final.usda"]
        if command == "run"
        else ["settle", "--scene", "scene.usda"]
    )
    parsed = build_parser().parse_args(
        [*arguments, "--screenshot-timeout", "7.5"]
    )
    assert parsed.screenshot_timeout == 7.5


@pytest.mark.parametrize("timeout", ["0", "nan", "inf"])
def test_cli_screenshot_timeout_invalid_value_is_rejected(timeout, capsys):
    with pytest.raises(SystemExit) as failure:
        build_parser().parse_args(
            [
                "settle",
                "--scene",
                "scene.usda",
                "--screenshot-timeout",
                timeout,
            ]
        )
    assert failure.value.code == 2
    assert "positive finite" in capsys.readouterr().err


def test_cli_generate_existing_output_fails_before_simulator_start(
    tmp_path, capsys
):
    output = tmp_path / "existing.usda"
    output.write_text("user data")
    result = main(["generate", "missing.yaml", "--output", str(output)])
    assert result == 1
    assert output.read_text() == "user data"


def test_cli_generate_missing_input_reports_error_without_simulator(
    tmp_path, capsys
):
    result = main(
        ["generate", "absent.yaml", "--output", str(tmp_path / "new.usda")]
    )
    assert result == 1
    assert "absent.yaml" in capsys.readouterr().err


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize(
    "alias", ["source", "output", "source_symlink", "parent_symlink"]
)
def test_cli_settle_screenshot_alias_reports_conflict_before_launcher(
    tmp_path, monkeypatch, capsys, replace, alias
):
    source = tmp_path / "source.usda"
    source.write_bytes(b"source content")
    output = tmp_path / "new.usda"
    screenshot = source if alias.startswith("source") else output
    if alias == "source_symlink":
        screenshot = tmp_path / "alias.png"
        screenshot.symlink_to(source)
    elif alias == "parent_symlink":
        directory = tmp_path / "alias"
        directory.symlink_to(tmp_path, target_is_directory=True)
        screenshot = directory / output.name

    def launch_app(**kwargs):
        raise RuntimeError("Unexpected simulator startup")

    monkeypatch.setitem(
        sys.modules,
        "robo_orchard_sim.launcher",
        SimpleNamespace(SimpleIsaacAppLauncher=launch_app),
    )
    arguments = [
        "settle",
        "--scene",
        str(source),
        "--output",
        str(output),
        "--screenshot",
        str(screenshot),
    ]
    if replace:
        arguments.append("--replace")

    result = main(arguments)

    error = capsys.readouterr().err
    assert (result, "conflict" in error) == (1, True), error
    assert source.read_bytes() == b"source content"


@pytest.mark.parametrize("destination", ["usd", "png"])
@pytest.mark.parametrize("dangling", [False, True])
def test_cli_settle_replace_existing_destination_preserves_file(
    tmp_path, monkeypatch, capsys, destination, dangling
):
    source = tmp_path / "source.usda"
    source.write_bytes(b"source content")
    output = tmp_path / "new.usda"
    screenshot = tmp_path / "view.png"
    protected = output if destination == "usd" else screenshot
    target = tmp_path / "missing"
    if dangling:
        protected.symlink_to(target)
    else:
        protected.write_bytes(b"user content")

    def launch_app(**kwargs):
        raise RuntimeError("Unexpected simulator startup")

    monkeypatch.setitem(
        sys.modules,
        "robo_orchard_sim.launcher",
        SimpleNamespace(SimpleIsaacAppLauncher=launch_app),
    )

    result = main(
        [
            "settle",
            "--scene",
            str(source),
            "--output",
            str(output),
            "--screenshot",
            str(screenshot),
            "--replace",
        ]
    )

    error = capsys.readouterr().err
    assert (result, str(protected) in error) == (1, True), error
    if dangling:
        assert protected.is_symlink() and not target.exists()
    else:
        assert protected.read_bytes() == b"user content"


@pytest.mark.parametrize("command", ["run", "generate", "settle"])
def test_cli_simulation_commands_default_to_headless_camera_rendering(
    tmp_path, monkeypatch, command
):
    monkeypatch.chdir(tmp_path)
    asset_root = tmp_path / "library"
    asset_root.mkdir()
    build_asset_index(str(asset_root))
    output = tmp_path / "final.usda"
    if command == "settle":
        source = tmp_path / "source.usda"
        source.write_text("#usda 1.0\n", encoding="utf-8")
        arguments = ["settle", "--scene", str(source)]
    else:
        source = tmp_path / "selection.yaml"
        source.write_text(
            "objects: [{name: cube, uuid: test}]\n", encoding="utf-8"
        )
        arguments = [command, str(source), "--asset-root", str(asset_root)]
    arguments.extend(["--output", str(output)])
    configuration = {}

    def launch_app(**kwargs):
        configuration.update(kwargs)
        raise RuntimeError("Stopped at the simulator boundary")

    monkeypatch.setitem(
        sys.modules,
        "robo_orchard_sim.launcher",
        SimpleNamespace(SimpleIsaacAppLauncher=launch_app),
    )

    result = main(arguments)

    assert (result, configuration) == (
        1,
        {
            "launcher_args": {"video": True},
            "headless": True,
            "enable_cameras": True,
            "virtual_display": False,
            "device": "cuda:0",
            "kit_args": "",
        },
    )


def test_check_run_outputs_new_paths_returns_absolute_paths(tmp_path):
    output = tmp_path / "new.usda"
    screenshot = tmp_path / "new.png"
    assert check_run_outputs(output, screenshot=screenshot) == (
        output.absolute(),
        screenshot.absolute(),
    )


@pytest.mark.parametrize("destination", ["usd", "png"])
def test_check_run_outputs_existing_file_preserves_content(
    tmp_path, destination
):
    output = tmp_path / "new.usda"
    screenshot = tmp_path / "new.png"
    existing = output if destination == "usd" else screenshot
    existing.write_bytes(b"user content")
    with pytest.raises(FileExistsError):
        check_run_outputs(output, screenshot=screenshot)
    assert existing.read_bytes() == b"user content"


@pytest.mark.parametrize("destination", ["usd", "png"])
def test_check_run_outputs_dangling_symlink_rejects_write(
    tmp_path, destination
):
    output = tmp_path / "new.usda"
    screenshot = tmp_path / "new.png"
    link = output if destination == "usd" else screenshot
    link.symlink_to(tmp_path / "absent")
    with pytest.raises(FileExistsError):
        check_run_outputs(output, screenshot=screenshot)
    assert link.is_symlink()


@pytest.mark.parametrize("alias", ["same", "parent_symlink", "source"])
def test_check_run_outputs_aliased_paths_rejects_conflict(tmp_path, alias):
    output = tmp_path / "new.usda"
    source = tmp_path / "selection.yaml"
    screenshot = output
    if alias == "parent_symlink":
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real, target_is_directory=True)
        output = real / "new.usda"
        screenshot = link / "new.usda"
    elif alias == "source":
        screenshot = source
    with pytest.raises(ValueError, match="conflict"):
        check_run_outputs(output, screenshot=screenshot, source=source)


def test_cli_run_replace_flag_reports_usage_error():
    build_parser().parse_args(
        ["run", "selection.yaml", "--output", "final.usda"]
    )
    with pytest.raises(SystemExit) as failure:
        build_parser().parse_args(
            ["run", "selection.yaml", "--output", "final.usda", "--replace"]
        )
    assert failure.value.code == 2


@pytest.mark.parametrize("steps", [0, -1])
def test_cli_run_nonpositive_steps_reports_precheck_error(
    tmp_path, capsys, steps
):
    result = main(
        [
            "run",
            "missing.yaml",
            "--output",
            str(tmp_path / "final.usda"),
            "--steps",
            str(steps),
        ]
    )
    error = capsys.readouterr().err
    assert result == 1
    assert "precheck" in error and "steps must be positive" in error


@pytest.mark.parametrize("destination", ["usd", "png"])
def test_cli_run_existing_output_reports_precheck_and_preserves_file(
    tmp_path, capsys, destination
):
    output = tmp_path / "final.usda"
    screenshot = tmp_path / "view.png"
    existing = output if destination == "usd" else screenshot
    existing.write_bytes(b"user content")
    result = main(
        [
            "run",
            "missing.yaml",
            "--output",
            str(output),
            "--screenshot",
            str(screenshot),
        ]
    )
    assert (result, existing.read_bytes()) == (1, b"user content")
    assert "precheck" in capsys.readouterr().err


def test_cli_run_missing_input_reports_precheck_without_application(
    tmp_path, capsys
):
    result = main(
        ["run", "absent.yaml", "--output", str(tmp_path / "final.usda")]
    )
    error = capsys.readouterr().err
    assert result == 1
    assert "precheck" in error and "absent.yaml" in error


@pytest.mark.parametrize(
    "content, message",
    [
        ("[]", "mapping"),
        ("objects: []", "empty"),
        ("objects: [{name: cube, uuid: rigid}]\nextra: 1", "Unknown"),
    ],
)
def test_cli_run_invalid_request_reports_precheck_error(
    tmp_path, capsys, content, message
):
    source = tmp_path / "selection.yaml"
    source.write_text(content, encoding="utf-8")
    result = main(
        ["run", str(source), "--output", str(tmp_path / "final.usda")]
    )
    error = capsys.readouterr().err
    assert result == 1
    assert "precheck" in error and message in error
