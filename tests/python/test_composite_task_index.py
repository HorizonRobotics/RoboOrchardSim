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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import errno
import os

import pytest
import yaml


def write_task(directory, name, source, count=2):
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "scene": {
            "type": "generated_usd",
            "params": {"usd_path": os.path.relpath(source, path.parent)},
        },
        "task": {
            "params": {
                "full_instruction": "Put the apple in the plate.",
                "subtask_queue": [
                    {
                        "id": f"step_{index}",
                        "task_type": "place_a2b",
                        "instruction": "Put the apple in the plate.",
                        "role_bindings": {
                            "pick": {"scene_name": "objects/apple"},
                            "place": {"scene_name": "objects/plate"},
                        },
                    }
                    for index in range(count)
                ],
            }
        },
    }
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


@pytest.fixture
def index_case(tmp_path):
    source = tmp_path / "fruits_plate_oven_kettle.usda"
    source.touch()
    first = write_task(tmp_path, "banana_oven.yaml", source)
    second = write_task(tmp_path, "pear_kettle.yaml", source)
    index = tmp_path / source.stem / "task_index.yaml"
    index.parent.mkdir()
    index.write_text(
        yaml.safe_dump(
            {
                "task_type": "composite",
                "configs": [
                    {"yaml": "../banana_oven.yaml", "max_steps": 900},
                    {"yaml": "../pear_kettle.yaml"},
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return source, first, second, index


def test_load_task_index_relative_paths_preserves_scene_group(index_case):
    from robo_orchard_sim.benchmark.composite.task_index import (
        load_task_index,
    )

    source, first, second, index = index_case
    loaded = load_task_index(index)
    assert (loaded.path, loaded.usd_path, loaded.configs) == (
        index.resolve(),
        source.resolve(),
        (
            {"yaml": "../banana_oven.yaml", "max_steps": 900},
            {"yaml": "../pear_kettle.yaml"},
        ),
    )


@pytest.mark.parametrize(
    "field",
    [
        "asset_root",
        "seed",
        "episode_num",
        "shards",
        "swap",
        "task_name",
        "instruction_mode",
    ],
)
def test_load_task_index_unapproved_override_raises_value_error(
    index_case, field
):
    from robo_orchard_sim.benchmark.composite.task_index import (
        load_task_index,
    )

    source, first, second, index = index_case
    payload = yaml.safe_load(index.read_text(encoding="utf-8"))
    payload["configs"][0][field] = 1
    index.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown config fields"):
        load_task_index(index)


def test_load_task_index_mixed_sources_raises_value_error(index_case):
    from robo_orchard_sim.benchmark.composite.task_index import (
        load_task_index,
    )

    source, first, second, index = index_case
    other = source.with_name("drawer_scene.usda")
    other.touch()
    write_task(second.parent, second.name, other)
    with pytest.raises(ValueError, match="same USDA"):
        load_task_index(index)


@pytest.mark.parametrize(
    "change",
    [
        {"configs": []},
        {"task_type": ""},
        {"task_name": "fruits_plate_oven_kettle"},
        {"instruction_mode": "full"},
        {"configs": [{"yaml": "missing.yaml"}]},
        {"configs": [{"yaml": "${TASK_INDEX_UNSET}/task.yaml"}]},
        {
            "configs": [
                {"yaml": "../banana_oven.yaml"},
                {"yaml": "../fruits_plate_oven_kettle/../banana_oven.yaml"},
            ]
        },
        {"configs": [{"yaml": "../banana_oven.yaml", "num_rounds": 1}]},
        {
            "configs": [
                {"yaml": "../banana_oven.yaml", "subtask_max_steps": [50]}
            ]
        },
    ],
)
def test_load_task_index_invalid_input_raises_value_error(
    index_case, change, monkeypatch
):
    from robo_orchard_sim.benchmark.composite.task_index import (
        load_task_index,
    )

    monkeypatch.delenv("TASK_INDEX_UNSET", raising=False)
    source, first, second, index = index_case
    payload = yaml.safe_load(index.read_text(encoding="utf-8"))
    payload.update(change)
    index.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_task_index(index)


def test_append_task_index_existing_entries_preserves_old_overrides(
    index_case,
):
    from robo_orchard_sim.benchmark.composite.task_index import (
        append_task_index,
        load_task_index,
    )

    source, first, second, index = index_case
    new_task = write_task(index.parent, "task_0001.yaml", source, count=3)
    append_task_index(index, new_task)
    assert load_task_index(index).configs == (
        {"yaml": "../banana_oven.yaml", "max_steps": 900},
        {"yaml": "../pear_kettle.yaml"},
        {"yaml": "task_0001.yaml"},
    )


def test_append_task_index_ordinary_index_rejects_composite_config(index_case):
    from robo_orchard_sim.benchmark.composite.task_index import (
        append_task_index,
    )

    _, first, _, index = index_case
    payload = yaml.safe_load(index.read_text(encoding="utf-8"))
    payload["task_type"] = "place_a2b"
    index.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot append to a non-composite"):
        append_task_index(index, first)
    assert yaml.safe_load(index.read_text(encoding="utf-8")) == payload


def test_append_task_index_generated_config_keeps_old_task_bytes(index_case):
    from robo_orchard_sim.benchmark.composite.task_index import (
        append_task_index,
    )

    source, first, second, index = index_case
    before = (first.read_bytes(), second.read_bytes())
    new_task = write_task(index.parent, "task_0001.yaml", source)
    append_task_index(index, new_task)
    assert (first.read_bytes(), second.read_bytes()) == before


def test_append_task_index_duplicate_path_leaves_index_bytes_unchanged(
    index_case,
):
    from robo_orchard_sim.benchmark.composite.task_index import (
        append_task_index,
    )

    source, first, second, index = index_case
    before = index.read_bytes()
    append_task_index(index, first)
    assert index.read_bytes() == before


@pytest.mark.parametrize(
    "error",
    [
        OSError("index publication blocked"),
        OSError(errno.EXDEV, "index publication blocked"),
    ],
)
def test_append_task_index_publication_failure_preserves_old_index(
    index_case, monkeypatch, error
):
    from robo_orchard_sim.benchmark.composite.task_index import (
        append_task_index,
    )

    source, first, second, index = index_case
    before = index.read_bytes()
    new_task = write_task(index.parent, "task_0001.yaml", source)

    def fail_replace(source_path, target_path):
        raise error

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="publication blocked"):
        append_task_index(index, new_task)
    assert (index.read_bytes(), new_task.is_file()) == (before, True)


def test_preflight_task_index_new_scene_does_not_create_empty_index(
    index_case,
):
    from robo_orchard_sim.benchmark.composite.task_index import (
        preflight_task_index,
    )

    source, first, second, index = index_case
    destination = index.parent / "new" / "task_index.yaml"
    preflight_task_index(destination, source)
    assert not destination.exists()


def test_append_task_index_new_scene_publishes_first_config(index_case):
    from robo_orchard_sim.benchmark.composite.task_index import (
        append_task_index,
    )

    source, first, second, index = index_case
    destination = index.parent / "new" / "task_index.yaml"
    append_task_index(destination, first)
    assert yaml.safe_load(destination.read_text()) == {
        "task_type": "composite",
        "configs": [{"yaml": "../../banana_oven.yaml"}],
    }


def test_preflight_task_index_missing_source_creates_no_index(tmp_path):
    from robo_orchard_sim.benchmark.composite.task_index import (
        preflight_task_index,
    )

    source = tmp_path / "missing.usda"
    index = tmp_path / "output" / "task_index.yaml"
    with pytest.raises(ValueError, match="Missing USDA file"):
        preflight_task_index(index, source)
    assert not index.exists()


def test_task_index_non_identifier_usda_filename_accepts_source(
    tmp_path,
):
    from robo_orchard_sim.benchmark.composite.task_index import (
        append_task_index,
        load_task_index,
    )

    source = tmp_path / "scene.with.dot.usda"
    source.touch()
    task_yaml = write_task(tmp_path, "task.yaml", source)
    index = tmp_path / "task_index.yaml"
    append_task_index(index, task_yaml)
    assert load_task_index(index).usd_path == source.resolve()
