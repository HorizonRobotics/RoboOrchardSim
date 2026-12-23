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

# Currently only Isaac Lab Camera and TiledCamera are supported.
# TODO:
# 1. Unify Different camera implementation, such as isaac.lab or isaac.sim


from __future__ import annotations
import weakref
from typing import Literal, Sequence, Tuple, TypeVar

import isaacsim.core.utils.stage as stage_utils
import torch
from isaaclab.sensors.camera import (
    Camera as _Camera,
    TiledCamera as _TiledCamera,
)
from isaaclab.sensors.camera.camera_cfg import CameraCfg as _CameraCfg
from isaaclab.sensors.camera.tiled_camera_cfg import (
    TiledCameraCfg as _TiledCameraCfg,
)
from isaaclab.utils.math import (
    convert_camera_frame_orientation_convention,
)
from isaacsim.core.utils.stage import get_stage_up_axis
from pydantic import AliasChoices, ConfigDict, Field
from robo_orchard_core.devices.cameras.camera import CameraBaseCfg
from robo_orchard_core.utils.config import TorchTensor
from robo_orchard_core.utils.math import math_utils

from robo_orchard_sim.ext.cfg_wrappers.sensor_cfg import SensorBaseCfg
from robo_orchard_sim.ext.cfg_wrappers.sim.spawners.sensors_cfg import (
    FisheyeCameraCfg,
    PinholeCameraCfg,
)
from robo_orchard_sim.ext.models.sensors.isaac_camera import (
    IsaacCameraMixin,
)
from robo_orchard_sim.utils.config import (
    ClassType,
    Config,
)

CameraType = TypeVar("CameraType", bound="Camera | TiledCamera")
CameraMountType = Literal["external", "wrist"]
"""Physical camera installation type, independent of scene asset names."""

_FRANKA_CAMERA_PRIM_PATH_MARKERS = (
    "/franka_panda/",
    "/panda_droid/",
)


def _restore_fabric_local_xform(view) -> None:
    """Restore fixed Franka-family camera mounts from USD local transforms.

    At PLAY, USD world poses can lag behind PhysX and corrupt the derived
    camera mount. Restore authored local poses, including over runtime pose
    overrides. Write the existing Fabric attribute: SetLocalXformFromUsd()
    changes Fabric buckets and invalidates cached Warp selections.
    """
    if not any(
        marker in prim_path
        for prim_path in view.prim_paths
        for marker in _FRANKA_CAMERA_PRIM_PATH_MARKERS
    ):
        return

    _sync_fabric_local_xform_from_usd(view)


def _sync_fabric_local_xform_from_usd(
    view, env_ids: Sequence[int] | None = None
) -> None:
    """Mirror authored local transforms without invalidating Fabric views."""
    import usdrt
    from pxr import Usd, UsdGeom
    from usdrt import Gf as RtGf

    if not view._use_fabric:
        return

    # Avoid first-read USD sync, whose app.update() can stall during PLAY.
    if not view._fabric_initialized:
        view._initialize_fabric()

    fabric_stage = usdrt.Usd.Stage.Attach(stage_utils.get_current_stage_id())
    hierarchy = usdrt.hierarchy.IFabricHierarchy().get_fabric_hierarchy(
        fabric_stage.GetFabricId(),
        fabric_stage.GetStageIdAsStageId(),
    )
    indices = range(len(view.prims)) if env_ids is None else env_ids
    for index in indices:
        usd_prim = view.prims[index]
        prim_path = view.prim_paths[index]
        usd_local = UsdGeom.Xformable(usd_prim).GetLocalTransformation(
            Usd.TimeCode.Default()
        )
        rows = [
            [usd_local[row][column] for column in range(4)] for row in range(4)
        ]
        fabric_local = RtGf.Matrix4d(*[value for row in rows for value in row])

        fabric_prim = fabric_stage.GetPrimAtPath(prim_path)
        local_attr = fabric_prim.GetAttribute("omni:fabric:localMatrix")
        if not local_attr or not local_attr.IsValid():
            raise RuntimeError(
                f"Fabric local matrix is unavailable for '{prim_path}'."
            )
        local_attr.Set(fabric_local)
    hierarchy.update_world_xforms()
    # Keep subsequent reads from syncing stale USD world poses again.
    view._fabric_usd_sync_done = True


def _get_local_camera_poses(
    camera: Camera | TiledCamera,
    env_ids: Sequence[int] | None,
    convention: Literal["opengl", "ros", "world"],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the camera mount through the Isaac view adapter."""
    if not camera.is_initialized:
        raise RuntimeError("Camera must be initialized before reading poses.")
    positions, orientations = camera._view.get_local_poses(env_ids)
    orientations = convert_camera_frame_orientation_convention(
        orientations, origin="opengl", target=convention
    )
    return positions.clone(), orientations.clone()


def _set_local_camera_poses(
    camera: Camera | TiledCamera,
    positions: torch.Tensor,
    orientations: torch.Tensor,
    env_ids: Sequence[int] | None,
    convention: Literal["opengl", "ros", "world"],
) -> None:
    """Write USD and Fabric mounts together and invalidate captured data."""
    if not camera.is_initialized:
        raise RuntimeError("Camera must be initialized before setting poses.")
    if env_ids is not None and len(env_ids) == 0:
        return
    orientations = convert_camera_frame_orientation_convention(
        orientations, origin=convention, target="opengl"
    )
    camera._view.set_local_poses(positions, orientations, env_ids)
    # IsaacLab's local setter writes USD even in Fabric mode. Rendering and
    # pose observations must see the same updated mount in both backends.
    _sync_fabric_local_xform_from_usd(camera._view, env_ids)
    camera.reset(env_ids)


class Camera(_Camera, IsaacCameraMixin):
    """Wrapper class for isaac lab Camera.

    This class wraps the isaac lab Camera sensor and provides
    :py:class:`BatchCameraBase` properties and methods.

    In addition, this class provides a hook handler for after capture
    event (triggered by `_update_buffers_impl`).


    """

    def __init__(self, cfg: CameraCfg | SemanticCameraCfg | _CameraCfg):
        self._mount_type: CameraMountType = (
            cfg.mount_type if isinstance(cfg, CameraCfg) else "external"
        )
        IsaacCameraMixin.__init__(self, cfg)
        if isinstance(cfg, (CameraCfg, SemanticCameraCfg)):
            dict_cfg = dict(cfg.__dict__)
            dict_cfg.pop("mount_type")
            _Camera.__init__(self, _CameraCfg(**dict_cfg))
        else:
            _Camera.__init__(self, cfg)

    @property
    def mount_type(self) -> CameraMountType:
        """Return project metadata not forwarded to Isaac configuration."""
        return self._mount_type

    @property
    def local_frame_id(self) -> str:
        return self.cfg.prim_path

    def get_local_poses(
        self,
        env_ids: Sequence[int] | None = None,
        convention: Literal["opengl", "ros", "world"] = "ros",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return parent-frame positions (m) and wxyz camera orientations."""
        return _get_local_camera_poses(self, env_ids, convention)

    def set_local_poses(
        self,
        positions: torch.Tensor,
        orientations: torch.Tensor,
        env_ids: Sequence[int] | None = None,
        convention: Literal["opengl", "ros", "world"] = "ros",
    ) -> None:
        """Set parent-frame mounts without changing the parent attachment."""
        _set_local_camera_poses(
            self, positions, orientations, env_ids, convention
        )

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        super()._update_buffers_impl(env_ids)
        self.after_capture_hook_handler(weakref.proxy(self))

    def _initialize_impl(self):
        """Initialize the camera sensor."""

        # clear the sensor prims to avoid timeline bug.
        self._sensor_prims = []

        # # skip
        # prim_paths_expr = self.cfg.prim_path
        # if not isinstance(prim_paths_expr, list):
        #     prim_paths_expr = [prim_paths_expr]
        # prim_paths = []
        # for prim_path_expression in prim_paths_expr:
        #     prim_paths = prim_paths + find_matching_prim_paths(
        #         prim_path_expression
        #     )
        # if len(prim_paths) == 0:
        #     warnings.warn(
        #         f"Cannot find prim path for {prim_paths_expr}. Skip "
        #     )
        #     return

        result = super()._initialize_impl()
        _restore_fabric_local_xform(self._view)
        return result


class TiledCamera(_TiledCamera, IsaacCameraMixin):
    """Wrapper class for isaac lab TiledCamera.

    This class wraps the isaac lab Camera sensor and provides
    :py:class:`BatchCameraBase` properties and methods.

    In addition, this class provides a hook handler for after capture
    event (triggered by `_update_buffers_impl`).
    """

    def __init__(self, cfg: CameraCfg | _TiledCameraCfg):
        self._mount_type: CameraMountType = (
            cfg.mount_type if isinstance(cfg, CameraCfg) else "external"
        )
        IsaacCameraMixin.__init__(self, cfg)
        if isinstance(cfg, CameraCfg):
            dict_cfg = dict(cfg.__dict__)
            dict_cfg.pop("mount_type")
            _TiledCamera.__init__(self, _TiledCameraCfg(**dict_cfg))
        else:
            _TiledCamera.__init__(self, cfg)

    @property
    def mount_type(self) -> CameraMountType:
        """Return project metadata not forwarded to Isaac configuration."""
        return self._mount_type

    @property
    def local_frame_id(self) -> str:
        return self.cfg.prim_path

    def get_local_poses(
        self,
        env_ids: Sequence[int] | None = None,
        convention: Literal["opengl", "ros", "world"] = "ros",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return parent-frame positions (m) and wxyz camera orientations."""
        return _get_local_camera_poses(self, env_ids, convention)

    def set_local_poses(
        self,
        positions: torch.Tensor,
        orientations: torch.Tensor,
        env_ids: Sequence[int] | None = None,
        convention: Literal["opengl", "ros", "world"] = "ros",
    ) -> None:
        """Set parent-frame mounts without changing the parent attachment."""
        _set_local_camera_poses(
            self, positions, orientations, env_ids, convention
        )

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        super()._update_buffers_impl(env_ids)
        self.after_capture_hook_handler(weakref.proxy(self))

    def _initialize_impl(self):
        # clear the sensor prims to avoid timeline bug.
        self._sensor_prims = []
        result = super()._initialize_impl()
        _restore_fabric_local_xform(self._view)
        return result


class CameraOffset(Config):
    """The offset pose of the sensor's frame from the sensor's parent frame.

    This class extend isaaclab's CameraCfg.OffsetCfg to support
    `toward_target` property, which is used to calculate the rotation
    quaternion based on the position of the camera and the target
    position to look at.

    """

    xyz: tuple[float, float, float] | TorchTensor = Field(
        default=(0.0, 0.0, 0.0),
        validation_alias=AliasChoices("xyz", "trans", "pos"),
    )
    """3D ranslation vector or position.

    Defaults to (0.0, 0.0, 0.0)."""

    quat: tuple[float, float, float, float] | TorchTensor = Field(
        default=(1.0, 0.0, 0.0, 0.0),
        validation_alias=AliasChoices("quat", "rot", "orientation"),
    )

    @property
    def pos(self):
        return self.xyz

    @pos.setter
    def pos(self, value):
        self.xyz = value

    @property
    def rot(self):
        return self.quat

    @rot.setter
    def rot(self, value):
        self.quat = value

    @property
    def trans(self):
        return self.xyz

    @trans.setter
    def trans(self, value):
        self.xyz = value

    toward_target: Tuple[float, float, float] | None = Field(
        default=None, exclude=True
    )
    """The target position to look at. This property is used only for
    initialization. If set, the `rot` property will be calculated based
    on the `pos` and `toward_target` properties.
    """

    convention: Literal["world", "ros", "opengl"] = "ros"
    """The convention of the rotation quaternion.

    This property is used to be compatible with Isaac Lab's camera.
    """

    def __post_init__(self):
        if self.toward_target is not None:
            if self.rot is not None and self.rot != (1.0, 0.0, 0.0, 0.0):
                raise ValueError(
                    "Cannot set both `toward_target` and `rot` at the same time."  # noqa
                )
        if self.toward_target is not None:
            target = torch.tensor(
                self.toward_target, dtype=torch.float32, device="cpu"
            )
            if target.dim() == 1:
                target = target.unsqueeze(0)

            if not torch.is_tensor(self.trans):
                eye = torch.tensor(
                    self.trans, dtype=torch.float32, device="cpu"
                )
            else:
                eye = self.trans.to(
                    dtype=torch.float32, device="cpu", copy=True
                )

            if eye.dim() == 1:
                eye = eye.unsqueeze(0)

            try:
                get_stage_up_axis()
            except Exception as e:
                raise RuntimeError(
                    f"Try to get UsdStage up axis failed: {e}. "
                    "Please create stage before using `toward_target`."
                    f"Current stage: {stage_utils.get_current_stage()}"
                )

            # create_rotation_matrix_from_view always return
            # orientation in opengl convention
            up_axis = stage_utils.get_stage_up_axis()
            view_convention = self.convention
            if view_convention == "ros":
                view_convention = "cam"

            if up_axis == "Z":
                rot_mat = math_utils.rotation_matrix_from_view(
                    camera_position=eye,
                    at=target,
                    up=((0, 0, 1.0),),
                    device="cpu",
                    view_convention=view_convention,
                )
            elif up_axis == "Y":
                rot_mat = math_utils.rotation_matrix_from_view(
                    camera_position=eye,
                    at=target,
                    up=((0, 1.0, 0),),
                    device="cpu",
                    view_convention=view_convention,
                )

            rot_mat = math_utils.matrix_to_quaternion(rot_mat)
            self.rot = tuple(rot_mat.flatten().tolist())
            self.toward_target = None


class CameraCfg(SensorBaseCfg[CameraType], CameraBaseCfg[CameraType]):
    """Camera configuration.

    The base class config for camera sensors. It can be used to configure
    Camera, TiledCamera, etc.

    Unlike CamaraCfg in isaac lab, this class leave attributes that are
    related to semantic segmentation to its subclass SemanticCameraCfg.

    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mount_type: CameraMountType = "external"
    """Installation metadata preserved in project config, not Isaac config."""

    offset: CameraOffset = CameraOffset()
    """The offset pose of the sensor's frame from the sensor's parent frame.

    Defaults to identity.
    """

    width: int
    """Width of the image in pixels."""

    height: int
    """Height of the image in pixels."""

    # spawn: IsaacConfigType[PinholeCameraCfg | FisheyeCameraCfg] | None = None
    spawn: PinholeCameraCfg | FisheyeCameraCfg | None = None
    """Spawn configuration for the asset.

    If None, then the prim is not spawned by the asset. Instead, it is assumed
    that the  asset is already present in the scene.
    """

    data_types: list[str] = ["rgb"]
    """List of sensor names/types to enable for the camera. """

    update_latest_camera_pose: bool = True
    """Whether to refresh the camera pose every step.

    IsaacLab 2.3.2 defaults this to ``False`` to save compute cost, in which
    case ``asset.data.quat_w_world`` stays initialized as ``[0, 0, 0, 0]``
    (an invalid quaternion) and any downstream consumer of ``quat_w_ros`` /
    ``quat_w_opengl`` gets NaN via convention conversion.  Our observation
    terms (see ``ext/envs/managers/observations/transform_frame.py``) read
    ``quat_w_ros`` at each step, so we opt in to per-step pose refresh here.
    """


class SemanticCameraCfg(CameraCfg[Camera]):
    """Configuration for a camera sensor with semantic segmentation.

    This class extends the CameraCfg class to include semantic attributes.
    It is also identical to CameraCfg class in isaac lab.
    """

    class_type: ClassType[Camera] = Camera

    colorize_semantic_segmentation: bool = True
    # for semantic segmentation only.
    colorize_instance_id_segmentation: bool = True
    # for semantic segmentation only.
    colorize_instance_segmentation: bool = True
    # for semantic segmentation only.
