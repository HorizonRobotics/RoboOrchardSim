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

"""Query assets, generate USD, settle USD, or run both with one Isaac app."""

from __future__ import annotations
import argparse
import json
import os
import sys
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import yaml

from robo_orchard_sim.scene_generation.runtime.scene_builder import (
    check_output,
    check_settle_outputs,
    validate_objects,
)


def positive_capture_timeout(value: str) -> float:
    """Parse a positive, finite capture wait timeout in seconds."""
    timeout = float(value)
    if not isfinite(timeout) or timeout <= 0:
        raise argparse.ArgumentTypeError(
            "screenshot timeout must be a positive finite value"
        )
    return timeout


def build_parser() -> argparse.ArgumentParser:
    """Define only the operations needed by the migrated scenegen Skill."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    query = commands.add_parser(
        "query", help="Query the existing AssetRegistry"
    )
    query.add_argument("--category")
    query.add_argument("--tag", action="append", default=[])
    query.add_argument("--spec-type")
    query.add_argument("--limit", type=int, default=20)
    query.add_argument("--output", type=Path)
    generate = commands.add_parser(
        "generate", help="Solve objects/predicates and write USD"
    )
    generate.add_argument("input", type=Path)
    generate.add_argument("--output", type=Path, required=True)
    settle = commands.add_parser(
        "settle", help="Settle, save and optionally screenshot USD"
    )
    settle.add_argument("--scene", type=Path, required=True)
    settle.add_argument("--output", type=Path)
    settle.add_argument("--replace", action="store_true")
    settle.add_argument("--screenshot", type=Path)
    settle.add_argument("--steps", type=int, default=300)
    run = commands.add_parser(
        "run", help="Generate, settle and capture with one Isaac application"
    )
    run.add_argument("input", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--screenshot", type=Path)
    run.add_argument("--steps", type=int, default=300)
    for subparser in (settle, run):
        subparser.add_argument(
            "--screenshot-timeout",
            type=positive_capture_timeout,
            default=30.0,
            help="Maximum capture callback wait in seconds (default: 30)",
        )
    for subparser in (query, generate, run):
        subparser.add_argument(
            "--asset-root", default=os.environ.get("ORCHARD_ASSET_LIBRARY")
        )
        subparser.add_argument("--asset-index", type=Path)
    for subparser in (generate, settle, run):
        subparser.add_argument("--device", default="cuda:0")
        subparser.add_argument("--kit-args", default="")
    return parser


def create_registry(arguments):
    """Use the existing index; never create a second scenegen catalog."""
    from robo_orchard_sim.asset_manager.registry.registry import AssetRegistry

    if not arguments.asset_root:
        raise ValueError("Set ORCHARD_ASSET_LIBRARY or --asset-root")
    return AssetRegistry(
        arguments.asset_root,
        index_path=arguments.asset_index,
        auto_build_index=False,
    )


def query_assets(arguments):
    """Report actual matching metadata and total count, with UUID identity."""
    from robo_orchard_sim.asset_manager.registry.types import AssetFilter

    if arguments.limit <= 0:
        raise ValueError("--limit must be positive")
    registry = create_registry(arguments)
    matches = registry.query(
        AssetFilter(
            category=arguments.category,
            tags=frozenset(arguments.tag),
            spec_type=arguments.spec_type,
        )
    )
    return {
        "total": len(matches),
        "assets": [asdict(meta) for meta in matches[: arguments.limit]],
    }


def json_default(value):
    """Serialize Registry set-valued attributes without changing meaning."""
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def read_run_request(source):
    """Validate a generation request before starting the simulator."""
    request = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(request, dict):
        raise ValueError("Scene input must be an objects/predicates mapping")
    extra = set(request) - {"objects", "predicates", "object_metadata"}
    if extra:
        raise ValueError(f"Unknown scene input fields: {sorted(extra)}")
    validate_objects(request.get("objects", []))
    return request


def run_command(arguments):
    """Own one app and flush task results before its shutdown."""
    from robo_orchard_sim.scene_generation.runtime import runner

    launcher = None
    work_dir = None
    timings = {}
    phase = "precheck"
    started = perf_counter()
    try:
        if arguments.steps <= 0:
            raise ValueError("--steps must be positive")
        output, screenshot = runner.check_run_outputs(
            arguments.output,
            screenshot=arguments.screenshot,
            source=arguments.input,
        )
        request = read_run_request(arguments.input.expanduser())
        registry = create_registry(arguments)
        work_dir = (
            Path.cwd().resolve() / ".tmp" / "scene-generation" / uuid4().hex
        )
        work_dir.mkdir(parents=True, exist_ok=False)
        phase = "app_launch"
        started = perf_counter()
        runner.report_phase(phase, work_dir)
        from robo_orchard_sim.launcher import SimpleIsaacAppLauncher

        launcher = SimpleIsaacAppLauncher(
            launcher_args={"video": True},
            headless=True,
            enable_cameras=True,
            virtual_display=False,
            device=arguments.device,
            kit_args=arguments.kit_args,
        )
        timings[phase] = perf_counter() - started
        result = runner.run_scene(
            launcher.app,
            registry,
            request,
            output,
            work_dir=work_dir,
            num_steps=arguments.steps,
            screenshot=screenshot,
            screenshot_timeout=arguments.screenshot_timeout,
            device=arguments.device,
        )
        timings.update(result["timings_seconds"])
        result["timings_seconds"] = dict(timings)
        phase = "result_output"
        started = perf_counter()
        text = json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=json_default,
        )
        print(text, flush=True)
        return 0
    except Exception as error:
        if isinstance(error, runner.SceneRunError):
            phase = error.phase
            work_dir = error.work_dir
            timings.update(error.timings_seconds)
        else:
            timings[phase] = perf_counter() - started
        candidates = [arguments.output, arguments.screenshot]
        if work_dir is not None:
            candidates.append(work_dir / "solved.usda")
        diagnostic = {
            "error": str(error),
            "phase": phase,
            "work_dir": str(work_dir) if work_dir is not None else None,
            "timings_seconds": timings,
            "existing_artifacts": [
                str(path.expanduser().absolute())
                for path in candidates
                if path is not None and path.expanduser().is_file()
            ],
        }
        print(
            "scenegen error: " + json.dumps(diagnostic, ensure_ascii=False),
            file=sys.stderr,
            flush=True,
        )
        return 1
    finally:
        try:
            sys.stdout.flush()
        finally:
            try:
                sys.stderr.flush()
            finally:
                if launcher is not None:
                    try:
                        runner.report_phase("app_close", work_dir)
                    finally:
                        launcher.close()


def main(argv: list[str] | None = None) -> int:
    """Validate file/input errors before starting the Isaac app."""
    arguments = build_parser().parse_args(argv)
    if arguments.command == "run":
        return run_command(arguments)
    launcher = None
    try:
        if arguments.command == "query":
            if arguments.output is not None and (
                arguments.output.exists() or arguments.output.is_symlink()
            ):
                raise FileExistsError(arguments.output)
            result = query_assets(arguments)
        else:
            request, registry = None, None
            if arguments.command == "generate":
                output = check_output(arguments.output)
                request = yaml.safe_load(
                    arguments.input.read_text(encoding="utf-8")
                )
                if not isinstance(request, dict):
                    raise ValueError(
                        "Scene input must be an objects/predicates mapping"
                    )
                validate_objects(request.get("objects", []))
                registry = create_registry(arguments)
            else:
                if arguments.output is None and not arguments.replace:
                    raise ValueError(
                        "Supply --output, or --replace to update "
                        "the input scene"
                    )
                arguments.scene, output, arguments.screenshot = (
                    check_settle_outputs(
                        arguments.scene,
                        arguments.output or arguments.scene,
                        screenshot=arguments.screenshot,
                        replace=arguments.replace,
                    )
                )
                if arguments.steps <= 0:
                    raise ValueError("--steps must be positive")
            from robo_orchard_sim.launcher import SimpleIsaacAppLauncher
            from robo_orchard_sim.scene_generation.runtime import runner

            launcher = SimpleIsaacAppLauncher(
                launcher_args={"video": True},
                headless=True,
                enable_cameras=True,
                virtual_display=False,
                device=arguments.device,
                kit_args=arguments.kit_args,
            )
            if arguments.command == "generate":
                runner.generate_scene(
                    launcher.app,
                    registry,
                    request,
                    output,
                    device=arguments.device,
                )
                result = {
                    "scene": str(output),
                    "placement_solved": True,
                    "physics_executed": False,
                }
            else:
                runner.settle_scene(
                    launcher.app,
                    arguments.scene,
                    output,
                    num_steps=arguments.steps,
                    screenshot=arguments.screenshot,
                    screenshot_timeout=arguments.screenshot_timeout,
                    replace=arguments.replace,
                    device=arguments.device,
                )
                result = {
                    "scene": str(output),
                    "settled": True,
                    "screenshot": str(arguments.screenshot)
                    if arguments.screenshot
                    else None,
                }
        text = json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=json_default,
        )
        if arguments.command == "query" and arguments.output is not None:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            with arguments.output.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        print(text)
        return 0
    except Exception as error:
        print(f"scenegen error: {error}", file=sys.stderr)
        return 1
    finally:
        if launcher is not None:
            launcher.close()
