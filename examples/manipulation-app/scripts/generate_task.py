# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.

"""Inspect an existing scene or compile one reviewed task without an index."""

from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

import yaml

TASK_TYPES = (
    "pick_category",
    "place_a2b",
    "sorting",
    "exclusion",
    "composite",
)


def evaluation_fragment(task_type, output, *, name, instruction_mode=None):
    """Format direct references only; never edit an evaluation file."""
    entry = {"task_type": task_type, "yaml": str(output)}
    if task_type == "composite":
        entry["instruction_mode"] = instruction_mode or "full"
    elif instruction_mode is not None:
        raise ValueError("instruction_mode requires a composite task")
    return yaml.safe_dump(
        {"tasks": {name: entry}}, allow_unicode=True, sort_keys=False
    )


def main(argv: list[str] | None = None) -> int:
    """Validate the request before launching Isaac for config assembly."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for operation in ("inspect", "resolve", "generate"):
        command = commands.add_parser(operation)
        command.add_argument(
            "--asset-root", default=os.environ.get("ORCHARD_ASSET_LIBRARY")
        )
        command.add_argument("--asset-index")
        command.add_argument("--output", required=True, type=Path)
        if operation == "inspect":
            command.add_argument("--usd", required=True, type=Path)
        else:
            command.add_argument("--candidate", required=True, type=Path)
            command.add_argument(
                "--task-type", required=True, choices=TASK_TYPES
            )
        if operation == "generate":
            command.add_argument(
                "--item-number",
                type=int,
                help="Retain this input number under the --output directory",
            )
            command.add_argument(
                "--instruction-mode",
                choices=("full", "subtask"),
                help="Composite evaluation snippet only",
            )
    args = parser.parse_args(argv)
    launcher = None
    try:
        scratch = Path(__file__).resolve().parents[3] / ".tmp"
        scratch.mkdir(exist_ok=True)
        for variable in ("TMPDIR", "TMP", "TEMP"):
            os.environ[variable] = str(scratch)
        source = (
            args.usd if args.command == "inspect" else args.candidate
        ).expanduser()
        output = args.output.expanduser().absolute()
        if args.command == "generate":
            name = f"generated_{args.task_type}"
            if args.item_number is not None:
                if args.item_number < 1:
                    raise ValueError("Item numbers start at 1")
                name = f"task_{args.item_number:04d}"
                output = output / f"{name}.yaml"
            fragment = evaluation_fragment(
                args.task_type,
                output,
                name=name,
                instruction_mode=args.instruction_mode,
            )
        elif not output.resolve().is_relative_to(scratch.resolve()):
            raise ValueError(
                "inspect/resolve output must be under workspace .tmp"
            )
        from robo_orchard_sim.task_generation.generation import (
            check_generation_paths,
            generate_task,
            resolve_task,
        )

        check_generation_paths(source, output)
        if args.asset_index:
            check_generation_paths(args.asset_index)
        if not source.is_file():
            raise FileNotFoundError(source)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        if not args.asset_root:
            raise ValueError("Provide --asset-root or ORCHARD_ASSET_LIBRARY")
        from robo_orchard_sim.launcher import SimpleIsaacAppLauncher

        launcher = SimpleIsaacAppLauncher(
            enable_cameras=True, virtual_display=True
        )
        from robo_orchard_sim.asset_manager.registry import AssetRegistry
        from robo_orchard_sim.benchmark.composite.generation import (
            inspect_scene,
        )

        registry = AssetRegistry(
            args.asset_root,
            index_path=args.asset_index,
            auto_build_index=False,
        )
        if args.command == "generate":
            generate_task(args.task_type, source, output, registry)
            print(fragment)
        else:
            payload = (
                inspect_scene(source, registry)
                if args.command == "inspect"
                else resolve_task(args.task_type, source, registry)
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
            print(output)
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
