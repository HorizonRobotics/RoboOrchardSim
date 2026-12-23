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

from robo_orchard_sim.contracts.policy_binding import (
    CameraBinding,
    CanonicalPolicyInput,
    ManipulatorBinding,
    PolicyBindingSchema,
    PolicyRequirement,
)

__all__ = [
    "CameraBinding",
    "CanonicalPolicyInput",
    "ManipulatorBinding",
    "PolicyBindingSchema",
    "PolicyRequirement",
    "validate_policy_type",
]


def validate_policy_type(policy_type: object) -> None:
    """Reject model-specific policies with migration guidance."""
    if policy_type not in ("dummy", "server"):
        raise ValueError(
            f"Unsupported simulator policy type {policy_type!r}. "
            "Use 'dummy' for local tests, or set model_type: server and "
            "supply a model_yaml with policy: server, host, and port to "
            "connect to a remote WebSocket policy service."
        )
