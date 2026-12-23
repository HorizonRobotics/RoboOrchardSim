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

"""Camera mounting and reset integration without external scene assets."""

import math
from collections.abc import Sequence
from contextlib import contextmanager

import isaaclab.envs  # noqa: F401
import pytest
import torch
from isaaclab.sensors.camera.camera_cfg import CameraCfg as NativeCameraCfg
from isaaclab.sensors.camera.tiled_camera_cfg import (
    TiledCameraCfg as NativeTiledCameraCfg,
)
from robo_orchard_core.envs.managers.events import (
    EventManagerCfg,
    EventTermBase,
    EventTermBaseCfg,
)
from robo_orchard_core.envs.managers.observations.observation_manager import (
    ObservationGroupCfg,
    ObservationManagerCfg,
)

from robo_orchard_sim.ext.cfg_wrappers.assets_cfg import AssetBaseCfg
from robo_orchard_sim.ext.cfg_wrappers.managers.scene_entity_cfg import (
    SceneEntityCfg,
)
from robo_orchard_sim.ext.cfg_wrappers.materials import PreviewSurfaceCfg
from robo_orchard_sim.ext.cfg_wrappers.sim.simulation_cfg import SimulationCfg
from robo_orchard_sim.ext.cfg_wrappers.sim.spawners.lights_cfg import (
    DomeLightCfg,
)
from robo_orchard_sim.ext.cfg_wrappers.sim.spawners.shapes_cfg import CuboidCfg
from robo_orchard_sim.ext.envs import (
    IsaacEnvContextManager,
    IsaacManagerBasedEnv,
    IsaacManagerBasedEnvCfg,
)
from robo_orchard_sim.ext.envs.manager_based_env import ResetEvent
from robo_orchard_sim.ext.envs.managers.events.camera_pose_reset import (
    CameraPoseResetTermCfg,
)
from robo_orchard_sim.ext.envs.managers.observations.camera import (
    CameraObservationTermCfg,
)
from robo_orchard_sim.ext.envs.managers.observations.transform_frame import (
    FrameTransformTermCfg,
)
from robo_orchard_sim.ext.models.assets.xform_asset import XFormPrimAsset
from robo_orchard_sim.ext.models.scenes.asset_scene import AssetSceneCfg
from robo_orchard_sim.ext.models.sensors.camera import (
    Camera,
    CameraCfg,
    CameraOffset,
    PinholeCameraCfg,
    SemanticCameraCfg,
    TiledCamera,
)
from robo_orchard_sim.orchard_env.task_templates.task_events import (
    build_camera_reset_terms,
)
from robo_orchard_sim.orchard_env.task_templates.task_params import (
    TaskCameraResetConfig,
)
from robo_orchard_sim.utils.config import ClassType_co

CAMERA_NAMES = ("cameras/primary", "cameras/secondary")
AXES = ("x", "y", "z", "roll", "pitch", "yaw")
BOUNDS = {
    "x": (-0.08, 0.06),
    "y": (-0.07, 0.05),
    "z": (-0.04, 0.03),
    "roll": (-0.12, 0.08),
    "pitch": (-0.09, 0.11),
    "yaw": (-0.10, 0.07),
}
DEFAULT_BOUNDS = {
    "x": (-0.03, 0.03),
    "y": (-0.03, 0.03),
    "z": (-0.02, 0.02),
    "roll": (-0.05, 0.05),
    "pitch": (-0.05, 0.05),
    "yaw": (-0.05, 0.05),
}
WRIST_BOUNDS = {
    "x": (-0.002, 0.002),
    "y": (-0.002, 0.002),
    "z": (-0.002, 0.002),
    "roll": (-0.01, 0.01),
    "pitch": (-0.01, 0.01),
    "yaw": (-0.01, 0.01),
}


def _quat_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quaternion.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*quaternion.shape[:-1], 3, 3)


def _pose_snapshot(env: IsaacManagerBasedEnv) -> torch.Tensor:
    poses = []
    for name in CAMERA_NAMES:
        xyz, quat = env.scene[name].get_local_poses(convention="opengl")
        poses.append(torch.cat((xyz, quat), dim=-1))
    return torch.stack(poses).clone()


def _pose_as_matrix(pose: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        (pose[..., :3], _quat_matrix(pose[..., 3:]).flatten(-2)), dim=-1
    )


def _camera_cfg(camera_type, name: str, *, attached: bool) -> CameraCfg:
    parent = "{ENV_REGEX_NS}/Mount" if attached else "{ENV_REGEX_NS}"
    return CameraCfg(
        class_type=camera_type,
        prim_path=f"{parent}/{name}",
        offset=CameraOffset(
            xyz=(0.0, 0.0, 1.4),
            quat=(0.0, math.cos(0.15), 0.0, -math.sin(0.15)),
            convention="ros",
        ),
        height=64,
        width=64,
        data_types=["rgb"],
        spawn=PinholeCameraCfg(
            focal_length=12.0,
            horizontal_aperture=20.0,
            clipping_range=(0.01, 20.0),
        ),
    )


def _scene_cfg(camera_type, *, with_cameras=True) -> AssetSceneCfg:
    assets = {
        "objects": {
            "mount": AssetBaseCfg(
                class_type=XFormPrimAsset,
                prim_path="{ENV_REGEX_NS}/Mount",
                spawn=CuboidCfg(size=(0.04, 0.04, 0.04)),
            ),
            "marker": AssetBaseCfg(
                class_type=XFormPrimAsset,
                prim_path="{ENV_REGEX_NS}/Marker",
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=(-0.35, 0.0, 0.15)
                ),
                spawn=CuboidCfg(
                    size=(0.25, 0.3, 0.3),
                    visual_material=PreviewSurfaceCfg(
                        diffuse_color=(1.0, 0.03, 0.03)
                    ),
                ),
            ),
        },
        "background": {
            "light": AssetBaseCfg(
                class_type=XFormPrimAsset,
                prim_path="/World/Light",
                spawn=DomeLightCfg(intensity=2000.0),
            ),
        },
    }
    if with_cameras:
        assets["cameras"] = {
            "primary": _camera_cfg(camera_type, "Primary", attached=True),
            "secondary": _camera_cfg(camera_type, "Secondary", attached=False),
        }
    return AssetSceneCfg(
        num_envs=2,
        env_spacing=4.0,
        replicate_physics=False,
        assets=assets,
    )


@pytest.fixture
def camera_env(app):
    @contextmanager
    def create(
        *,
        camera_type=Camera,
        use_fabric=True,
        camera_reset=None,
        late_reset=False,
        rerender_on_reset=False,
        with_cameras=True,
        wrist_primary=False,
    ):
        terms = {}
        if camera_reset is not None:
            terms["camera_pose_reset"] = camera_reset
        if late_reset:
            terms["late_object_reset"] = _LateObjectResetTermCfg(
                trigger_topic="reset"
            )
        observations = ObservationManagerCfg(groups={})
        if with_cameras and camera_type is Camera:
            observations = ObservationManagerCfg(
                groups={
                    "sensors": ObservationGroupCfg(
                        terms={
                            "camera": CameraObservationTermCfg(
                                asset_cfg=SceneEntityCfg(name=CAMERA_NAMES[0])
                            ),
                            "tf": FrameTransformTermCfg(
                                world_parent=True,
                                child_asset_cfg=SceneEntityCfg(
                                    name=CAMERA_NAMES[0]
                                ),
                            ),
                        }
                    ),
                }
            )
        scene = _scene_cfg(camera_type, with_cameras=with_cameras)
        if wrist_primary:
            scene.assets["cameras"]["primary"].mount_type = "wrist"
        config = IsaacManagerBasedEnvCfg(
            sim=SimulationCfg(dt=1.0 / 60.0, use_fabric=use_fabric),
            scene=scene,
            decimation=1,
            events=EventManagerCfg(terms=terms),
            observations=observations,
            rerender_on_reset=rerender_on_reset,
        )
        with IsaacEnvContextManager(
            config, with_new_stage=True, disable_exit_on_stop=True
        ) as env:
            for _ in range(3):
                env.step()
            yield env

    return create


@pytest.mark.parametrize(
    "camera_type,source",
    [
        (Camera, "project"),
        (TiledCamera, "project"),
        (Camera, "semantic"),
        (Camera, "native"),
        (TiledCamera, "native"),
    ],
)
def test_camera_mount_metadata_runtime_creation_preserves_project_config(
    camera_env, camera_type, source
):
    config = _camera_cfg(camera_type, "Primary", attached=True)
    config.prim_path = "/World/envs/env_0/Mount/Primary"
    config.mount_type = "wrist"
    if source == "semantic":
        config = SemanticCameraCfg.from_dict(config.to_dict())
    elif source == "native":
        native_type = (
            NativeCameraCfg if camera_type is Camera else NativeTiledCameraCfg
        )
        config = native_type(
            class_type=camera_type,
            prim_path=config.prim_path,
            offset=config.offset,
            width=config.width,
            height=config.height,
            spawn=config.spawn,
            data_types=config.data_types,
            update_latest_camera_pose=config.update_latest_camera_pose,
        )
    original = (
        config.prim_path,
        config.width,
        config.height,
        config.offset,
    )

    with camera_env(with_cameras=False) as env:
        camera = camera_type(config)
        env.sim.reset()
        camera.update(env.sim.get_physics_dt(), force_recompute=True)
        assert camera.mount_type == (
            "external" if source == "native" else "wrist"
        )
        if source != "native":
            assert config.mount_type == "wrist"
        assert (
            config.prim_path,
            config.width,
            config.height,
            config.offset,
        ) == original
        del camera


class _LateObjectResetTerm(
    EventTermBase[ResetEvent, IsaacManagerBasedEnv, "_LateObjectResetTermCfg"]
):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.env = env

    def __call__(self, event_msg: ResetEvent):
        ids = event_msg.env_ids
        if ids is None:
            ids = list(range(self.env.num_envs))
        marker = self.env.scene["objects/marker"]
        positions = self.env.scene.env_origins[ids] + torch.tensor(
            [0.15, 0.0, 0.15], device=self.env.device
        )
        orientations = torch.tensor(
            [1.0, 0.0, 0.0, 0.0], device=self.env.device
        ).repeat(len(ids), 1)
        marker.write_root_state_to_sim(
            positions=positions, orientations=orientations, env_ids=ids
        )
        # A later event may consume the sensor's pre-render cache.
        self.env.scene[CAMERA_NAMES[0]].get_camera_data()

    def reset(self, env_ids: Sequence[int] | None = None):
        pass


class _LateObjectResetTermCfg(
    EventTermBaseCfg[_LateObjectResetTerm, SceneEntityCfg]
):
    class_type: ClassType_co[_LateObjectResetTerm] = _LateObjectResetTerm


class _RecordCapture:
    def __init__(self):
        self.image = None
        self.pose = None

    def record_pre_reset(self):
        pass

    def record_post_reset(self, observations, cur_time):
        camera = observations["sensors"]["camera"]["rgb"]
        self.image = camera.sensor_data.clone()
        self.pose = torch.cat((camera.pose.xyz, camera.pose.quat), dim=-1)

    def close(self):
        pass


@pytest.mark.parametrize(
    "camera_type,use_fabric,convention",
    [
        (Camera, True, "ros"),
        (Camera, False, "opengl"),
        (TiledCamera, True, "opengl"),
        (TiledCamera, False, "ros"),
    ],
)
def test_camera_local_pose_selected_environment_preserves_pose_convention(
    camera_env, camera_type, use_fabric, convention
):
    with camera_env(camera_type=camera_type, use_fabric=use_fabric) as env:
        camera = env.scene[CAMERA_NAMES[0]]
        xyz, quaternion = camera.get_local_poses(convention=convention)
        expected_xyz = xyz.clone()
        expected_quaternion = quaternion.clone()
        expected_xyz[1] += torch.tensor([0.12, -0.07, 0.04], device=env.device)
        expected_quaternion[1] = torch.tensor(
            [math.cos(0.2), math.sin(0.2), 0.0, 0.0], device=env.device
        )

        camera.set_local_poses(
            positions=expected_xyz[1:],
            orientations=expected_quaternion[1:],
            env_ids=[1],
            convention=convention,
        )
        actual_xyz, actual_quaternion = camera.get_local_poses(
            convention=convention
        )
        other_convention = "opengl" if convention == "ros" else "ros"
        _, converted_quaternion = camera.get_local_poses(
            convention=other_convention
        )
        convention_rotation = torch.diag(
            torch.tensor([1.0, -1.0, -1.0], device=env.device)
        )

        torch.testing.assert_close(
            torch.cat(
                (
                    _pose_as_matrix(
                        torch.cat((actual_xyz, actual_quaternion), -1)
                    ),
                    _quat_matrix(converted_quaternion).flatten(-2),
                ),
                -1,
            ),
            torch.cat(
                (
                    _pose_as_matrix(
                        torch.cat((expected_xyz, expected_quaternion), -1)
                    ),
                    (
                        _quat_matrix(expected_quaternion) @ convention_rotation
                    ).flatten(-2),
                ),
                -1,
            ),
            atol=2e-5,
            rtol=2e-5,
        )


@pytest.mark.parametrize("camera_type", [Camera, TiledCamera])
def test_camera_local_pose_parent_motion_preserves_randomized_mount(
    camera_env, camera_type
):
    with camera_env(camera_type=camera_type) as env:
        camera = env.scene[CAMERA_NAMES[0]]
        xyz, quaternion = camera.get_local_poses(convention="opengl")
        xyz += torch.tensor([0.11, 0.06, 0.03], device=env.device)
        camera.set_local_poses(xyz, quaternion, convention="opengl")
        env.sim.render()
        before = camera.data.pos_w.clone()
        mount = env.scene["objects/mount"]
        displacement = torch.tensor([0.3, -0.1, 0.15], device=env.device)
        orientations = torch.tensor(
            [1.0, 0.0, 0.0, 0.0], device=env.device
        ).repeat(env.num_envs, 1)

        mount.write_root_state_to_sim(
            positions=env.scene.env_origins + displacement,
            orientations=orientations,
        )
        env.step()
        camera.reset()

        torch.testing.assert_close(
            camera.data.pos_w - before,
            displacement.expand(env.num_envs, -1),
            atol=2e-4,
            rtol=2e-4,
        )


@pytest.mark.parametrize("camera_type", [Camera, TiledCamera])
@pytest.mark.parametrize(
    "configuration,bounds",
    [
        pytest.param(
            {"pose_ranges": {"external": BOUNDS}}, [BOUNDS] * 2, id="explicit"
        ),
        pytest.param(None, [DEFAULT_BOUNDS] * 2, id="task-preset"),
        pytest.param(
            {"pose_ranges": {"wrist": WRIST_BOUNDS, "external": BOUNDS}},
            [WRIST_BOUNDS, BOUNDS],
            id="mount-types",
        ),
        pytest.param(
            {
                "pose_ranges": {"external": BOUNDS},
                "camera_pose_ranges": {
                    CAMERA_NAMES[0]: {"x": (-0.002, 0.002)},
                },
            },
            [dict.fromkeys(AXES, (0.0, 0.0)) | {"x": (-0.002, 0.002)}, BOUNDS],
            id="camera-override",
        ),
        pytest.param(
            {
                "pose_ranges": {"external": BOUNDS},
                "camera_pose_ranges": {CAMERA_NAMES[0]: WRIST_BOUNDS},
            },
            [WRIST_BOUNDS, BOUNDS],
            id="named-six-axis",
        ),
        pytest.param(
            {
                "pose_ranges": {"external": BOUNDS},
                "camera_pose_ranges": {CAMERA_NAMES[0]: {}},
            },
            [dict.fromkeys(AXES, (0.0, 0.0)), BOUNDS],
            id="named-empty-disables-noise",
        ),
    ],
)
def test_camera_pose_reset_all_scene_cameras_samples_stay_in_parent_bounds(
    camera_env, camera_type, configuration, bounds
):
    wrist_primary = (
        configuration is not None and "wrist" in configuration["pose_ranges"]
    )
    with camera_env(
        camera_type=camera_type, wrist_primary=wrist_primary
    ) as env:
        nominal = _pose_snapshot(env)
        if configuration is None:
            config = build_camera_reset_terms(
                TaskCameraResetConfig(
                    enable=True, preset="default_camera_pose"
                )
            )["camera_reset_event"]
        else:
            config = CameraPoseResetTermCfg(
                trigger_topic="reset", **configuration
            )
        term = config(env=env)
        samples = []

        for seed in range(5):
            term(ResetEvent(seed=seed, env_ids=None))
            samples.append(_pose_snapshot(env))

        sampled = torch.stack(samples)
        rotation = _quat_matrix(sampled[..., 3:]) @ _quat_matrix(
            nominal[..., 3:]
        ).transpose(-1, -2)
        rpy = torch.stack(
            (
                torch.atan2(rotation[..., 2, 1], rotation[..., 2, 2]),
                torch.asin((-rotation[..., 2, 0]).clamp(-1, 1)),
                torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0]),
            ),
            dim=-1,
        )
        deltas = torch.cat((sampled[..., :3] - nominal[..., :3], rpy), -1)
        limits = torch.tensor(
            [[camera[axis] for axis in AXES] for camera in bounds],
            device=env.device,
        )
        flat_samples = deltas.transpose(0, 1).reshape(2, -1, len(AXES))
        spread = flat_samples.amax(dim=1) - flat_samples.amin(dim=1)
        varying_axes = limits[..., 0] < limits[..., 1]
        assert bool(
            torch.all(deltas >= limits[:, None, :, 0] - 2e-5)
            & torch.all(deltas <= limits[:, None, :, 1] + 2e-5)
            & torch.all(spread[varying_axes] > 1e-6)
        ), "Every configured axis must vary and remain in its nominal bounds."


@pytest.mark.parametrize(
    "field",
    ["pose_ranges", "camera_pose_ranges"],
)
@pytest.mark.parametrize(
    "pose_range",
    [
        pytest.param({"unknown": (-0.1, 0.1)}, id="unknown-axis"),
        pytest.param({"x": (math.nan, 0.1)}, id="nan-endpoint"),
        pytest.param({"x": (0.0, math.inf)}, id="positive-infinity"),
        pytest.param({"x": (-math.inf, 0.0)}, id="negative-infinity"),
        pytest.param({"x": (0.1, -0.1)}, id="reversed-interval"),
    ],
)
def test_camera_pose_reset_invalid_sampling_range_raises_value_error(
    pose_range,
    field,
):
    value = (
        {"external": pose_range}
        if field == "pose_ranges"
        else {CAMERA_NAMES[0]: pose_range}
    )
    with pytest.raises(ValueError):
        CameraPoseResetTermCfg(trigger_topic="reset", **{field: value})


@pytest.mark.parametrize("overrides", [{}, {CAMERA_NAMES[0]: {"x": (0, 0)}}])
def test_camera_pose_reset_same_seed_reproduces_mounts(camera_env, overrides):
    with camera_env() as env:
        term = CameraPoseResetTermCfg(
            trigger_topic="reset",
            pose_ranges={"external": BOUNDS},
            camera_pose_ranges=overrides,
        )(env=env)
        term(ResetEvent(seed=19, env_ids=None))
        first = _pose_snapshot(env)
        term(ResetEvent(seed=23, env_ids=None))

        term(ResetEvent(seed=19, env_ids=None))

        torch.testing.assert_close(_pose_snapshot(env), first)


def test_camera_pose_reset_unseeded_resets_continue_sampling(camera_env):
    with camera_env() as env:
        term = CameraPoseResetTermCfg(
            trigger_topic="reset", pose_ranges={"external": BOUNDS}
        )(env=env)
        term(ResetEvent(seed=19, env_ids=None))
        first = _pose_snapshot(env)

        term(ResetEvent(env_ids=None))

        assert not torch.allclose(_pose_snapshot(env), first)


@pytest.mark.parametrize(
    "overrides", [{}, dict.fromkeys(CAMERA_NAMES, WRIST_BOUNDS)]
)
def test_camera_pose_reset_camera_instances_sample_independent_offsets(
    camera_env,
    overrides,
):
    with camera_env() as env:
        nominal = _pose_snapshot(env)
        term = CameraPoseResetTermCfg(
            trigger_topic="reset",
            pose_ranges={"external": BOUNDS},
            camera_pose_ranges=overrides,
        )(env=env)

        term(ResetEvent(seed=19, env_ids=None))

        offsets = (_pose_snapshot(env) - nominal)[..., :3].reshape(-1, 3)
        assert torch.unique(offsets, dim=0).shape[0] == 4


@pytest.mark.parametrize("env_ids", [[1], []])
@pytest.mark.parametrize("overrides", [{}, {CAMERA_NAMES[0]: {"x": (0, 0)}}])
def test_camera_pose_reset_partial_scope_preserves_unselected_instances(
    camera_env, env_ids, overrides
):
    with camera_env() as env:
        before = _pose_snapshot(env)
        term = CameraPoseResetTermCfg(
            trigger_topic="reset",
            pose_ranges={"external": {"x": (0.1, 0.1)}},
            camera_pose_ranges=overrides,
        )(env=env)
        expected = before.clone()
        expected[:, env_ids, 0] += 0.1
        if overrides:
            expected[0, env_ids, 0] = before[0, env_ids, 0]

        term(ResetEvent(seed=19, env_ids=env_ids))

        torch.testing.assert_close(_pose_snapshot(env), expected)


@pytest.mark.parametrize(
    "configuration,match",
    [
        (
            {"camera_pose_ranges": {"cameras/typo": {"x": (0, 0)}}},
            "cameras/typo",
        ),
        (
            {"camera_pose_ranges": {"objects/mount": {"x": (0, 0)}}},
            "objects/mount",
        ),
        (
            {"pose_ranges": {"wrist": {"x": (0, 0)}}},
            "No camera pose range for mount type",
        ),
    ],
)
def test_camera_pose_reset_unresolved_configuration_raises_value_error(
    camera_env, configuration, match
):
    with camera_env() as env:
        config = CameraPoseResetTermCfg(
            trigger_topic="reset",
            **configuration,
        )

        with pytest.raises(ValueError, match=match):
            config(env=env)


def test_camera_pose_reset_selected_camera_preserves_other_cameras(camera_env):
    with camera_env() as env:
        expected = _pose_snapshot(env)
        expected[0, :, 0] += 0.1
        term = CameraPoseResetTermCfg(
            trigger_topic="reset",
            asset_cfgs=[SceneEntityCfg(name=CAMERA_NAMES[0])],
            pose_ranges={"external": {"x": (0.1, 0.1)}},
        )(env=env)

        term(ResetEvent(seed=19, env_ids=None))

        torch.testing.assert_close(_pose_snapshot(env), expected)


@pytest.mark.parametrize("reset_count", [1, 3])
def test_camera_pose_reset_fixed_offsets_preserve_nominal_parent_rotation(
    camera_env, reset_count
):
    angles = (0.4, -0.3, 0.2)
    with camera_env() as env:
        nominal = _pose_snapshot(env)
        pose_range = {
            axis: (value, value)
            for axis, value in zip(
                AXES, (0.1, -0.07, 0.03, *angles), strict=True
            )
        }
        term = CameraPoseResetTermCfg(
            trigger_topic="reset", pose_ranges={"external": pose_range}
        )(env=env)

        for _ in range(reset_count):
            term(ResetEvent(seed=19, env_ids=None))

        cx, cy, cz = (math.cos(angle) for angle in angles)
        sx, sy, sz = (math.sin(angle) for angle in angles)
        delta_rotation = torch.tensor(
            [
                [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
                [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
                [-sy, cy * sx, cy * cx],
            ],
            device=env.device,
        )
        expected_rotation = delta_rotation @ _quat_matrix(nominal[..., 3:])
        expected_translation = nominal[..., :3] + torch.tensor(
            [0.1, -0.07, 0.03], device=env.device
        )
        expected = torch.cat(
            (expected_translation, expected_rotation.flatten(-2)), dim=-1
        )
        torch.testing.assert_close(
            _pose_as_matrix(_pose_snapshot(env)),
            expected,
            atol=2e-5,
            rtol=2e-5,
        )


@pytest.mark.parametrize(
    "configuration",
    [
        pytest.param({}, id="neutral-default"),
        pytest.param({"pose_ranges": {"external": {}}}, id="explicit-empty"),
    ],
)
def test_camera_pose_reset_zero_ranges_restore_initial_installation(
    camera_env, configuration
):
    with camera_env() as env:
        nominal = _pose_snapshot(env)
        term = CameraPoseResetTermCfg(trigger_topic="reset", **configuration)(
            env=env
        )
        camera = env.scene[CAMERA_NAMES[0]]
        xyz, quaternion = camera.get_local_poses(convention="opengl")
        camera.set_local_poses(xyz + 0.2, quaternion, convention="opengl")

        term(ResetEvent(seed=19, env_ids=None))

        torch.testing.assert_close(_pose_snapshot(env), nominal)


@pytest.mark.parametrize("rerender_on_reset", [False, True])
@pytest.mark.parametrize("consumer", ["returned", "recorded"])
def test_camera_pose_reset_later_events_produce_fresh_first_image(
    camera_env, rerender_on_reset, consumer
):
    reset_cfg = CameraPoseResetTermCfg(
        trigger_topic="reset", pose_ranges={"external": {"y": (0.12, 0.12)}}
    )
    with camera_env(
        camera_reset=reset_cfg,
        late_reset=True,
        rerender_on_reset=rerender_on_reset,
    ) as env:
        camera = env.scene[CAMERA_NAMES[0]]
        before = camera.data.output["rgb"].clone()
        recorder = _RecordCapture()
        original_recorder = env.record_manager
        env.record_manager = recorder
        try:
            result = env.reset(seed=19)
            returned = result.observations["sensors"]["camera"]["rgb"]
            first = (
                returned.sensor_data.clone()
                if consumer == "returned"
                else recorder.image
            )
        finally:
            env.record_manager = original_recorder

        for _ in range(3):
            env.sim.render()
        camera.reset()
        stable = camera.data.output["rgb"].clone()
        first_error = (first.float() - stable.float()).abs().mean().item()
        old_error = (before.float() - stable.float()).abs().mean().item()
        assert first_error <= 2.0 and old_error > 2.0, (
            "The first image must show all reset events, not the old scene: "
            f"first-frame error={first_error}, old-frame error={old_error}."
        )


def test_camera_pose_reset_first_observation_matches_recorded_pose_and_tf(
    camera_env,
):
    reset_cfg = CameraPoseResetTermCfg(
        trigger_topic="reset", pose_ranges={"external": {"x": (0.12, 0.12)}}
    )
    with camera_env(camera_reset=reset_cfg, late_reset=True) as env:
        recorder = _RecordCapture()
        original_recorder = env.record_manager
        env.record_manager = recorder
        try:
            result = env.reset(seed=19)
        finally:
            env.record_manager = original_recorder
        observation = result.observations["sensors"]
        pose = observation["camera"]["rgb"].pose
        transform = observation["tf"].get_tf("world", CAMERA_NAMES[0])
        expected_pose = torch.cat((pose.xyz, pose.quat), dim=-1)
        transform_pose = torch.cat(
            (transform.xyz + env.scene.env_origins, transform.quat), dim=-1
        )

        torch.testing.assert_close(
            torch.stack(
                (
                    _pose_as_matrix(transform_pose),
                    _pose_as_matrix(recorder.pose),
                )
            ),
            _pose_as_matrix(expected_pose).expand(2, -1, -1),
            atol=2e-5,
            rtol=2e-5,
        )


def test_camera_pose_reset_scene_without_cameras_does_not_request_rerender(
    camera_env,
):
    reset_cfg = CameraPoseResetTermCfg(trigger_topic="reset")
    with camera_env(with_cameras=False, camera_reset=reset_cfg) as env:
        event = ResetEvent(seed=19, env_ids=None)
        term = reset_cfg(env=env)

        term(event)

        assert not event.rerender_required
