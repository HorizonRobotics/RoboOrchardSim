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

from pathlib import Path
from typing import Any

import yaml


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate mapping keys without loading runtime modules."""

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError(f"duplicate YAML key: {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """Load a mapping with insertion order and duplicate-key checking."""
    source = Path(path)
    try:
        payload = yaml.load(
            source.read_text(encoding="utf-8"), Loader=UniqueKeyLoader
        )
    except (ValueError, yaml.YAMLError) as error:
        raise ValueError(f"{source}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{source}: YAML must be a mapping")
    return payload
