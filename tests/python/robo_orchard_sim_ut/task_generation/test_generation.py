# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.

import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from robo_orchard_sim.asset_manager.resolver.asset_resolver import (
    AssetResolver,
)
from robo_orchard_sim.benchmark import build_task
from robo_orchard_sim.task_generation.generation import (
    generate_task,
    resolve_task,
)

LEFT = {"category": "banana", "selector": "leftmost"}
RIGHT = {"category": "banana", "selector": "rightmost"}
PLATE = {"category": "plate"}
PAIR = {"item": LEFT, "receiver": PLATE}
UPPER = {"object": {"category": "cabinet"}, "semantic_name": "upper drawer"}
LOWER = {"object": {"category": "cabinet"}, "semantic_name": "lower drawer"}
COMPOSITE_PARAMS = {
    "full_instruction": "Put the left banana on the plate.",
    "subtask_queue": [
        {
            "id": "place",
            "task_type": "place_a2b",
            "instruction": "Place it.",
            "role_queries": {
                "pick": {"object": LEFT},
                "place": {"object": PLATE},
            },
        }
    ],
}


@pytest.fixture
def candidate(generated_scene_case, tmp_path):
    def write(params):
        path = tmp_path / "candidate.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "scene": {
                        "type": "generated_usd",
                        "params": {
                            "usd_path": generated_scene_case.source_path.name
                        },
                    },
                    "embodiment": {"type": "panda_droid"},
                    "task": {"params": params},
                }
            )
        )
        return path

    return write


def round_trip(kind, source, registry):
    output = source.parent / "elsewhere" / "task.yaml"
    preview = resolve_task(kind, source, registry)
    result = generate_task(kind, source, output, registry)
    payload = yaml.safe_load(result.read_text())
    orchard = build_task(
        kind, resolver=AssetResolver(registry), config_path=str(result)
    )
    orchard.to_isaac_env_cfg()
    assert payload == preview
    return payload["task"]["params"]


@pytest.mark.parametrize(
    ("kind", "fields"),
    [
        ("pick_category", {"role_queries": {"pick": LEFT}}),
        ("place_a2b", {"role_queries": {"pick": LEFT, "place": PLATE}}),
        (
            "sorting",
            {"placements": [PAIR, {"item": RIGHT, "receiver": PLATE}]},
        ),
        ("exclusion", {"placements": [PAIR], "exclude": {"objects": [RIGHT]}}),
    ],
)
def test_native_generation_reviewed_query_builds_published_task(
    generated_scene_case, candidate, kind, fields
):
    source = candidate({"instruction": "完整指令。", **fields})
    params = round_trip(kind, source, generated_scene_case.registry)
    assert params["instruction"] == "完整指令。"


def test_generation_drawer_states_publish_physical_joint_ranges(
    generated_scene_case, candidate
):
    source = candidate(
        {
            "instruction": "Open the upper drawer. Keep the lower one closed.",
            "joint_goals": [{**UPPER, "state": "open"}],
            "exclude": {"joints": [{**LOWER, "state": "closed"}]},
        }
    )
    params = round_trip("exclusion", source, generated_scene_case.registry)
    upper = params["joint_goals"][0]
    lower = params["exclude"]["joints"][0]
    assert upper["joint"] == "desktop_drawer_2_joint"
    assert upper["position_range"] == pytest.approx([0.4, 0.405])
    assert lower["joint"] == "desktop_drawer_1_joint"
    assert lower["position_range"] == pytest.approx([-0.01, 0.01])


def test_generation_excluded_joint_outside_range_leaves_no_output(
    generated_scene_case, tmp_path, candidate
):
    source = candidate(
        {
            "instruction": "Place the banana without opening the drawer.",
            "placements": [PAIR],
            "exclude": {"joints": [{**UPPER, "position_range": [0.0, 0.01]}]},
        }
    )
    output = tmp_path / "task.yaml"
    registry = generated_scene_case.registry
    with pytest.raises(ValueError, match="initial position.*desktop_drawer_2"):
        generate_task("exclusion", source, output, registry)
    assert not output.exists()


def test_generation_changed_candidate_rejects_publication(
    generated_scene_case, tmp_path, candidate
):
    registry = generated_scene_case.registry
    source = candidate({"instruction": "Sort.", "placements": [PAIR]})
    resolve_task("sorting", source, registry)
    candidate({"instruction": "Sort.", "placements": [PAIR, PAIR]})
    output = tmp_path / "invalid.yaml"
    with pytest.raises(ValueError, match="duplicate item"):
        generate_task("sorting", source, output, registry)
    assert not output.exists()


def test_generation_published_task_does_not_create_index(
    generated_scene_case, tmp_path, candidate
):
    source = candidate({"instruction": "Sort.", "placements": [PAIR]})
    output = tmp_path / "published" / "task.yaml"
    generate_task("sorting", source, output, generated_scene_case.registry)
    assert not list(tmp_path.rglob("task_index.y*ml"))


def test_unified_generation_composite_candidate_keeps_legacy_binding(
    generated_scene_case, candidate
):
    source = candidate(COMPOSITE_PARAMS)
    params = round_trip("composite", source, generated_scene_case.registry)
    assert set(params) == {"full_instruction", "subtask_queue"}
    bindings = params["subtask_queue"][0]["role_bindings"]
    assert bindings["pick"]["scene_name"] == "objects/banana"


@pytest.mark.parametrize(
    ("kind", "mode", "extra"),
    [
        ("sorting", None, {}),
        ("composite", None, {"instruction_mode": "full"}),
        ("composite", "subtask", {"instruction_mode": "subtask"}),
    ],
)
def test_generation_cli_published_batch_item_prints_direct_reference(
    candidate, tmp_path, monkeypatch, capsys, kind, mode, extra
):
    root = Path(__file__).resolve().parents[4]
    script = root / "examples/manipulation-app/scripts/generate_task.py"
    params = (
        COMPOSITE_PARAMS
        if kind == "composite"
        else {"instruction": "Sort.", "placements": [PAIR]}
    )
    source = candidate(params)
    output = tmp_path / "published"
    args = [
        str(script),
        "generate",
        f"--task-type={kind}",
        f"--candidate={source}",
        f"--output={output}",
        "--item-number=3",
        f"--asset-root={tmp_path}",
        f"--asset-index={tmp_path / 'asset_index.parquet'}",
    ]
    if mode is not None:
        args.append(f"--instruction-mode={mode}")
    monkeypatch.setattr(sys, "argv", args)
    for variable in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.setenv(variable, str(root / ".tmp"))
    monkeypatch.setattr(
        "robo_orchard_sim.launcher.SimpleIsaacAppLauncher", Mock()
    )
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(script), run_name="__main__")
    captured = capsys.readouterr()
    assert exit_info.value.code == 0, captured.err
    entry = {
        "task_type": kind,
        "yaml": str(output / "task_0003.yaml"),
        **extra,
    }
    assert yaml.safe_load(captured.out) == {"tasks": {"task_0003": entry}}
