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

"""Compile an agent-reviewed query queue to one reusable benchmark YAML."""

from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Validate file arguments before starting the existing Isaac launcher."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "resolve", "generate"):
        command = commands.add_parser(name)
        command.add_argument(
            "--usd" if name == "inspect" else "--candidate", required=True
        )
        command.add_argument(
            "--asset-root", default=os.environ.get("ORCHARD_ASSET_LIBRARY")
        )
        command.add_argument("--asset-index")
        command.add_argument("--output", required=True)
        command.add_argument("--task-index")
    args = parser.parse_args(argv)
    launcher = None
    try:
        workspace = Path(__file__).resolve().parents[3]
        scratch = workspace / ".tmp"
        scratch.mkdir(exist_ok=True)
        for variable in ("TMPDIR", "TMP", "TEMP"):
            os.environ[variable] = str(scratch)
        output = Path(args.output).expanduser().absolute()
        if args.command != "generate" and not output.resolve().is_relative_to(
            scratch.resolve()
        ):
            raise ValueError(
                "inspect/resolve output must be under workspace .tmp"
            )
        input_path = Path(
            args.usd if args.command == "inspect" else args.candidate
        ).expanduser()
        if not input_path.is_file():
            kind = "USD" if args.command == "inspect" else "candidate"
            raise ValueError(f"Missing {kind} file: {input_path}")
        if not args.asset_root:
            raise ValueError("Provide --asset-root or ORCHARD_ASSET_LIBRARY")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        index_path = None
        if args.task_index is not None:
            from robo_orchard_sim.benchmark.composite.task_index import (
                append_task_index,
                preflight_task_index,
                source_usda,
            )

            source = (
                input_path
                if args.command == "inspect"
                else source_usda(input_path)
            )
            index_path = preflight_task_index(args.task_index, source)
        from robo_orchard_sim.launcher import SimpleIsaacAppLauncher

        launcher = SimpleIsaacAppLauncher(
            enable_cameras=True, virtual_display=True
        )
        from robo_orchard_sim.asset_manager.registry import AssetRegistry
        from robo_orchard_sim.benchmark.composite.generation import (
            generate_composite_task,
            inspect_scene,
            resolve_candidate,
        )

        registry = AssetRegistry(args.asset_root, index_path=args.asset_index)
        if args.command == "generate":
            result = generate_composite_task(input_path, output, registry)
            print(f"Generated composite YAML: {result}")
            if index_path is not None:
                try:
                    append_task_index(index_path, result)
                except Exception as error:
                    print(
                        json.dumps(
                            {
                                "error": type(error).__name__,
                                "phase": "index_publish",
                                "message": str(error),
                                "generated_yaml": str(result),
                                "task_index": str(index_path),
                            },
                            ensure_ascii=False,
                        ),
                        file=sys.stderr,
                    )
                    return 1
                print("Use this entry in your existing evaluation config:")
                print(
                    "task_indexes:\n  - task_name: generated_composite\n"
                    "    yaml: "
                    + json.dumps(str(index_path))
                    + "\n    instruction_mode: subtask"
                )
                print(
                    "For indexed tasks, set subtask_max_steps in the "
                    "corresponding configs entry of the scene index YAML."
                )
            else:
                print("Use this entry in your existing evaluation config:")
                print(
                    "tasks:\n  generated_composite:\n"
                    "    task_type: composite\n    yaml: "
                    + json.dumps(str(result))
                    + "\n    instruction_mode: subtask"
                )
            print(
                "num_rounds is derived from the queue; "
                "subtask_max_steps is optional. Evaluation was not started."
            )
        else:
            payload = (
                inspect_scene(input_path, registry)
                if args.command == "inspect"
                else resolve_candidate(input_path, registry)
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
            print(str(output))
        return 0
    except Exception as error:
        print(
            json.dumps(
                {"error": type(error).__name__, "message": str(error)},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1
    finally:
        if launcher is not None:
            launcher.close()


if __name__ == "__main__":
    raise SystemExit(main())
