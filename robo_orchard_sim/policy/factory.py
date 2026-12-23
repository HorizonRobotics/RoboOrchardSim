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

from typing import Any

from robo_orchard_sim.policy import validate_policy_type
from robo_orchard_sim.policy.dummy.policy import DummyPolicyCfg
from robo_orchard_sim.policy.server import ServerPolicyCfg


def _cfg_get(model_cfg: Any, name: str, default=None):
    if isinstance(model_cfg, dict):
        return model_cfg.get(name, default)
    return getattr(model_cfg, name, default)


def create_policy_from_model_cfg(
    model_cfg: Any,
    *,
    embodiment_type: str | None = None,
):
    """Create a remote client or dummy policy config."""
    # Keep accepting this keyword from callers of the old model factory.
    del embodiment_type
    policy_name = _cfg_get(model_cfg, "policy")
    validate_policy_type(policy_name)
    if policy_name == "dummy":
        return DummyPolicyCfg()
    return ServerPolicyCfg(
        host=_cfg_get(model_cfg, "host", "127.0.0.1"),
        port=_cfg_get(model_cfg, "port", 8765),
        logging_tag=_cfg_get(model_cfg, "logging_tag"),
        remote_policy_type=_cfg_get(model_cfg, "remote_policy_type") or "full",
    )
