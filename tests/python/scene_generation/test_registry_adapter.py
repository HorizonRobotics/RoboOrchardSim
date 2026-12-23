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

"""Input validation before simulator-dependent spec construction."""

import pytest

from robo_orchard_sim.scene_generation.runtime.scene_builder import (
    validate_objects,
)


@pytest.mark.parametrize(
    "objects,message",
    [
        ([], "empty"),
        ([{"name": "cup", "uuid": "a"}] * 2, "Duplicate"),
        ([{"name": "../cup", "uuid": "a"}], "name"),
        ([{"name": "cup"}], "uuid"),
        ([{"name": "cup", "uuid": "a", "scale": [1, 0, 1]}], "scale"),
        (
            [{"name": "cup", "uuid": "a", "scale": [1, float("nan"), 1]}],
            "scale",
        ),
    ],
)
def test_validate_objects_invalid_input_raises_value_error(objects, message):
    with pytest.raises(ValueError, match=message):
        validate_objects(objects)


def test_validate_objects_same_uuid_different_names_retains_instances():
    objects = [{"name": "cup", "uuid": "a"}, {"name": "cup_1", "uuid": "a"}]
    assert validate_objects(objects) == objects
