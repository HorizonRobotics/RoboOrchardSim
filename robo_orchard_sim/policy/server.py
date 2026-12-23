#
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

"""WebSocket policy client for remote model inference.

The evaluator config uses `model_type: server`; its connection YAML
supplies the `host` and `port` of a compatible WebSocket policy service.
"""

import json
import struct
from typing import Any

import gymnasium as gym
import torch
from robo_orchard_core.policy.base import PolicyConfig, PolicyMixin
from robo_orchard_core.utils.config import ClassType
from robo_orchard_core.utils.logging import LoggerManager

from robo_orchard_sim.contracts.joint_command import UnifiedJointCommand
from robo_orchard_sim.contracts.policy_binding import CanonicalPolicyInput

logger = LoggerManager().get_child(__name__)

_MAX_MSG = 200 * 1024 * 1024  # 200 MB – large enough for image payloads
_HEADER_SIZE_BYTES = 8


def _encode_tensor_payload(value: torch.Tensor) -> dict[str, Any]:
    cpu_value = value.detach().cpu()
    return {
        "dtype": str(cpu_value.dtype).removeprefix("torch."),
        "shape": list(cpu_value.shape),
        "data": memoryview(cpu_value.contiguous().numpy()).tobytes(),
    }


def _decode_tensor_payload(payload: dict[str, Any]) -> torch.Tensor:
    dtype = getattr(torch, payload["dtype"])
    if isinstance(payload["data"], (bytes, bytearray, memoryview)):
        return torch.frombuffer(
            bytearray(payload["data"]),
            dtype=dtype,
        ).reshape(payload["shape"])
    return torch.tensor(payload["data"], dtype=dtype).reshape(payload["shape"])


def _extract_binary_tensors(value: Any, tensors: list[bytes]) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        tensor_idx = len(tensors)
        tensors.append(bytes(value))
        return {"__bytes_idx__": tensor_idx}
    if isinstance(value, dict):
        if "__tensor__" in value:
            tensor_payload = dict(value["__tensor__"])
            tensor_data = tensor_payload.pop("data")
            if isinstance(tensor_data, (bytes, bytearray, memoryview)):
                tensor_bytes = bytes(tensor_data)
            else:
                dtype = getattr(torch, tensor_payload["dtype"])
                tensor_bytes = (
                    torch.tensor(tensor_data, dtype=dtype)
                    .contiguous()
                    .numpy()
                    .tobytes()
                )
            tensor_idx = len(tensors)
            tensors.append(tensor_bytes)
            return {"__tensor__": tensor_payload, "__tensor_idx__": tensor_idx}
        return {
            key: _extract_binary_tensors(item, tensors)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_extract_binary_tensors(item, tensors) for item in value]
    return value


def _inject_binary_tensors(value: Any, tensors: list[bytes]) -> Any:
    if isinstance(value, dict):
        if "__bytes_idx__" in value:
            return tensors[value["__bytes_idx__"]]
        if "__tensor__" in value:
            tensor_payload = dict(value["__tensor__"])
            tensor_payload["data"] = tensors[value["__tensor_idx__"]]
            return {"__tensor__": tensor_payload}
        return {
            key: _inject_binary_tensors(item, tensors)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_inject_binary_tensors(item, tensors) for item in value]
    return value


def _encode_binary_message(payload: dict[str, Any]) -> bytes:
    tensors: list[bytes] = []
    header_payload = _extract_binary_tensors(payload, tensors)
    header_json = json.dumps(header_payload, separators=(",", ":")).encode(
        "utf-8"
    )
    tensor_blob = b"".join(
        struct.pack("!Q", len(tensor_bytes)) + tensor_bytes
        for tensor_bytes in tensors
    )
    return struct.pack("!Q", len(header_json)) + header_json + tensor_blob


def _decode_binary_message(message: bytes) -> dict[str, Any]:
    header_len = struct.unpack("!Q", message[:_HEADER_SIZE_BYTES])[0]
    header_start = _HEADER_SIZE_BYTES
    header_end = header_start + header_len
    header_payload = json.loads(
        message[header_start:header_end].decode("utf-8")
    )
    tensors: list[bytes] = []
    cursor = header_end
    while cursor < len(message):
        tensor_len = struct.unpack("!Q", message[cursor : cursor + 8])[0]
        cursor += 8
        tensors.append(message[cursor : cursor + tensor_len])
        cursor += tensor_len
    return _inject_binary_tensors(header_payload, tensors)


def _encode_value(value: Any) -> Any:
    if isinstance(value, UnifiedJointCommand):
        return {
            "__joint_command__": {
                "values": {"__tensor__": _encode_tensor_payload(value.values)},
                "joint_names": list(value.joint_names),
            }
        }
    if isinstance(value, torch.Tensor):
        return {"__tensor__": _encode_tensor_payload(value)}
    if isinstance(value, dict):
        return {key: _encode_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_encode_value(item) for item in value]
    if isinstance(value, tuple):
        return [_encode_value(item) for item in value]
    return value


def _decode_value(value: Any) -> Any:
    if isinstance(value, dict):
        if "__joint_command__" in value:
            payload = value["__joint_command__"]
            return UnifiedJointCommand(
                values=_decode_tensor_payload(payload["values"]["__tensor__"]),
                joint_names=tuple(payload["joint_names"]),
            )
        if "__tensor__" in value:
            return _decode_tensor_payload(value["__tensor__"])
        return {key: _decode_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_value(item) for item in value]
    return value


def _move_to_device(value: Any, device: str) -> Any:
    if isinstance(value, UnifiedJointCommand):
        return UnifiedJointCommand(
            values=value.values.to(device),
            joint_names=value.joint_names,
        )
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {
            key: _move_to_device(item, device) for key, item in value.items()
        }
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    return value


def _extract_obs_data(
    observations: dict | CanonicalPolicyInput,
) -> dict:
    """Encode canonical or legacy dictionary observations for transport."""
    if isinstance(observations, CanonicalPolicyInput):
        return _extract_canonical_obs_data(observations)

    obs: dict[str, Any] = {}
    if "/camera" in observations:
        cameras: dict[str, dict] = {}
        for term, td in observations["/camera"].items():
            out = td.get("output", td)
            cam: dict[str, Any] = {
                "rgb": _encode_tensor_payload(out["rgb"].sensor_data),
                "depth": _encode_tensor_payload(out["depth"].sensor_data),
            }
            m = getattr(out["rgb"], "intrinsic_matrices", None)
            if m is not None:
                cam["intrinsic_matrices"] = _encode_tensor_payload(m)
            pose = getattr(out["rgb"], "pose", None)
            if pose is not None:
                cam["pose"] = {
                    "xyz": _encode_tensor_payload(pose.xyz),
                    "quat": _encode_tensor_payload(pose.quat),
                }
            cameras[term] = cam
        obs["cameras"] = cameras
    if "/robot" in observations:
        robot: dict[str, Any] = {}
        for k, v in observations["/robot"].items():
            robot[k] = _encode_value(v)
        obs["robot"] = robot
    return obs


def _extract_canonical_obs_data(
    observations: CanonicalPolicyInput,
) -> dict[str, Any]:
    obs: dict[str, Any] = {
        "format": "canonical",
        "instruction": observations.instruction,
    }
    if observations.action_layout is not None:
        obs["action_layout"] = observations.action_layout.to_payload()
    if observations.timestamp_s is not None:
        obs["timestamp_s"] = observations.timestamp_s
    if observations.control_dt_s is not None:
        obs["control_dt_s"] = observations.control_dt_s
    cameras: dict[str, dict[str, Any]] = {}
    for slot, camera_obs in observations.cameras.items():
        cam: dict[str, Any] = {}
        if "rgb" in camera_obs:
            cam["rgb"] = _encode_tensor_payload(camera_obs["rgb"].sensor_data)
            intrinsic_matrices = getattr(
                camera_obs["rgb"],
                "intrinsic_matrices",
                None,
            )
            if intrinsic_matrices is not None:
                cam["intrinsic_matrices"] = _encode_tensor_payload(
                    intrinsic_matrices
                )
            pose = getattr(camera_obs["rgb"], "pose", None)
            if pose is not None:
                cam["pose"] = {
                    "xyz": _encode_tensor_payload(pose.xyz),
                    "quat": _encode_tensor_payload(pose.quat),
                }
        if "depth" in camera_obs:
            cam["depth"] = _encode_tensor_payload(
                camera_obs["depth"].sensor_data
            )
        cameras[slot] = cam
    obs["cameras"] = cameras

    manipulators: dict[str, Any] = {}
    for slot, manipulator_obs in observations.manipulators.items():
        manipulators[slot] = _encode_value(manipulator_obs)
    obs["manipulators"] = manipulators
    return obs


class PolicyClient:
    """WebSocket client for remote inference.

    The legacy `remote_policy_type` label does not affect the payload.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8765,
        logging_tag: str | None = None,
        remote_policy_type: str = "full",
    ):
        self._url = f"ws://{host}:{port}"
        self._ws = None
        self.logging_tag = logging_tag or f"client->{host}:{port}"
        self._remote_policy_type = remote_policy_type

    def _ensure_connected(self):
        if self._ws is None:
            try:
                from websockets.sync.client import connect
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "websockets is required to use the server policy client"
                ) from exc

            self._ws = connect(self._url, max_size=_MAX_MSG)
            logger.info(
                "[%s] Connected to policy server at %s",
                self.logging_tag,
                self._url,
            )

    def _send_request(self, request: dict[str, Any]) -> dict[str, Any]:
        self._ensure_connected()
        self._ws.send(_encode_binary_message(request))
        response = _decode_binary_message(self._ws.recv())
        if "logging_tag" in response:
            self.logging_tag = response["logging_tag"]
        if "error" in response:
            raise RuntimeError(f"Remote policy error: {response['error']}")
        return response

    @staticmethod
    def _resolve_instruction(
        observations: dict[str, Any] | CanonicalPolicyInput,
        instruction: str | None,
    ) -> str | None:
        if instruction is not None:
            return instruction
        if isinstance(observations, CanonicalPolicyInput):
            return observations.instruction
        return observations.get("instruction")

    def request_action(
        self,
        observations: dict[str, Any] | CanonicalPolicyInput,
        *,
        instruction: str | None = None,
    ) -> "RemoteAction":
        """Send observations to server and return predicted actions."""
        instruction = self._resolve_instruction(observations, instruction)
        req = {
            "type": "act",
            "obs_data": _extract_obs_data(observations),
            "instruction": instruction,
        }
        resp = self._send_request(req)
        actions = _decode_value(resp["actions"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        actions = _move_to_device(actions, device)
        return actions

    def request_action_sequence(
        self,
        observations: dict[str, Any] | CanonicalPolicyInput,
        *,
        instruction: str | None = None,
    ) -> list["RemoteAction"]:
        """Send observations to server and return predicted actions."""
        instruction = self._resolve_instruction(observations, instruction)
        req = {
            "type": "act_sequence",
            "obs_data": _extract_obs_data(observations),
            "instruction": instruction,
        }
        resp = self._send_request(req)
        actions = _decode_value(resp["actions"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        actions = _move_to_device(actions, device)
        if isinstance(actions, list):
            return actions
        return [actions]

    def reset_remote_policy(self) -> None:
        """Reset remote policy state such as cached action horizons."""
        self._send_request({"type": "reset"})

    def close(self):
        if self._ws:
            self._ws.close()
            self._ws = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


RemoteAction = UnifiedJointCommand | dict[str, torch.Tensor] | torch.Tensor


class ServerPolicy(PolicyMixin[dict[str, Any], RemoteAction]):
    """Policy adapter that forwards inference to a remote websocket server."""

    cfg: "ServerPolicyCfg"

    def __init__(
        self,
        cfg: "ServerPolicyCfg",
        observation_space: gym.Space | None = None,
        action_space: gym.Space | None = None,
    ) -> None:
        super().__init__(
            cfg=cfg,
            observation_space=observation_space,
            action_space=action_space,
        )
        self._client = self._build_client(cfg)
        self._cached_actions: list[RemoteAction] = []
        self._cached_index = 0

    def reset(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self.clear_pending_actions()
        self._client.reset_remote_policy()

    def clear_pending_actions(self) -> None:
        """Discard local actions without resetting the remote policy."""
        self._cached_actions = []
        self._cached_index = 0

    def has_pending_actions(self) -> bool:
        """Return whether the current chunk has unconsumed local actions."""
        return self._cached_index < len(self._cached_actions)

    def act(self, obs: dict[str, Any]) -> RemoteAction:
        if self._cached_index >= len(self._cached_actions):
            self._cached_actions = self._client.request_action_sequence(obs)
            self._cached_index = 0
        action = self._cached_actions[self._cached_index]
        self._cached_index += 1
        return action

    @property
    def logging_tag(self) -> str:
        """Return the best-known logging tag for diagnostics."""
        return self._client.logging_tag

    @staticmethod
    def _build_client(cfg: "ServerPolicyCfg") -> PolicyClient:
        return PolicyClient(
            host=cfg.host,
            port=cfg.port,
            logging_tag=cfg.logging_tag,
            remote_policy_type=cfg.remote_policy_type,
        )

    def close(self) -> None:
        self._client.close()

    def __del__(self):
        self.close()


class ServerPolicyCfg(PolicyConfig[ServerPolicy]):
    """Config for :class:`ServerPolicy`."""

    class_type: ClassType[ServerPolicy] = ServerPolicy

    host: str = "localhost"
    port: int = 8765
    logging_tag: str | None = None
    # TODO: Remove after Supervisor and other callers stop passing this
    # compatibility field and readiness plus evaluation pass without it.
    remote_policy_type: str = "full"
