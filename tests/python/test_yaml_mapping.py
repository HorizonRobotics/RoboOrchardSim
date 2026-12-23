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

import pytest


@pytest.mark.parametrize(
    "text",
    ["tasks: {}\ntasks: {}\n", "tasks:\n  apple: 1\n  apple: 2\n"],
)
def test_load_yaml_mapping_duplicate_keys_raises_value_error(tmp_path, text):
    from robo_orchard_sim.utils.yaml import load_yaml_mapping

    path = tmp_path / "input.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate YAML key"):
        load_yaml_mapping(path)


def test_load_yaml_mapping_mapping_preserves_insertion_order(tmp_path):
    from robo_orchard_sim.utils.yaml import load_yaml_mapping

    path = tmp_path / "input.yaml"
    path.write_text("task_indexes: []\ntasks: {}\n", encoding="utf-8")
    assert list(load_yaml_mapping(path)) == ["task_indexes", "tasks"]


@pytest.mark.parametrize("text", ["", "[]", "null"])
def test_load_yaml_mapping_non_mapping_raises_value_error(tmp_path, text):
    from robo_orchard_sim.utils.yaml import load_yaml_mapping

    path = tmp_path / "input.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_yaml_mapping(path)
