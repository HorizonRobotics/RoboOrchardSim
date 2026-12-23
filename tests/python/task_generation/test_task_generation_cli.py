# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.

import os
import subprocess
import sys
from pathlib import Path


def generate_batch_item(candidate, *options):
    root = Path(__file__).resolve().parents[3]
    script = root / "examples/manipulation-app/scripts/generate_task.py"
    pythonpath = os.pathsep.join(
        filter(None, (str(root), os.environ.get("PYTHONPATH")))
    )
    return subprocess.run(
        [
            sys.executable,
            str(script),
            "generate",
            "--task-type=sorting",
            f"--candidate={candidate}",
            f"--output={candidate.parent}",
            "--item-number=3",
            "--asset-root=",
            *options,
        ],
        cwd=root,
        env={**os.environ, "PYTHONPATH": pythonpath},
        capture_output=True,
        text=True,
        check=False,
    )


def test_generation_cli_native_instruction_mode_rejects_request(tmp_path):
    result = generate_batch_item(
        tmp_path / "candidate.yaml", "--instruction-mode=full"
    )
    assert result.returncode == 1
    assert "instruction_mode requires a composite task" in result.stderr


def test_generation_cli_index_alias_rejects_input(tmp_path):
    index = tmp_path / "task_index.yaml"
    index.touch()
    candidate = tmp_path / "candidate.yaml"
    candidate.symlink_to(index)
    result = generate_batch_item(candidate)
    assert result.returncode == 1
    assert "Task indexes" in result.stderr


def test_generation_cli_existing_batch_item_refuses_overwrite(tmp_path):
    candidate = tmp_path / "candidate.yaml"
    candidate.touch()
    existing = tmp_path / "task_0003.yaml"
    existing.write_text("original")
    result = generate_batch_item(candidate)
    assert result.returncode == 1
    assert "FileExistsError" in result.stderr
    assert existing.read_text() == "original"
