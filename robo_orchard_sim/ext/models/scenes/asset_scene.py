# Project RoboOrchard
#
# Copyright (c) 2024 Horizon Robotics. All Rights Reserved.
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

from pydantic import Field
from robo_orchard_core.utils.config import Config

from robo_orchard_sim.ext.cfg_wrappers.scenes_cfg import InteractiveSceneCfg
from robo_orchard_sim.ext.models.assets.asset_cfg import (
    GroupAssetCfg,
    GroupAssetCfgType,
)
from robo_orchard_sim.utils.generated_usd import GeneratedUsdReceiverGeometry

AssetNamespaceGroups = dict[str, GroupAssetCfg]
AssetSceneGroups = AssetNamespaceGroups | GroupAssetCfgType


class UsdSceneSource(Config):
    """Read-only USD layer composed before typed scene assets attach."""

    usd_path: str
    scaled_receivers: dict[str, GeneratedUsdReceiverGeometry] = Field(
        default_factory=dict
    )


class AssetSceneCfg(InteractiveSceneCfg):
    """Interactive scene cfg supporting flat or namespaced assets."""

    assets: AssetSceneGroups | None = None
    usd_source: UsdSceneSource | None = None
