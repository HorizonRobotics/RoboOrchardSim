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

"""Read scene-generation USD identities and composed geometry, read-only."""

from __future__ import annotations
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pxr import Usd

__all__ = [
    "GeneratedUsdBodyState",
    "GeneratedUsdInstance",
    "GeneratedUsdJointState",
    "GeneratedUsdReceiverGeometry",
    "GeneratedUsdSource",
    "read_generated_usd",
]

Vector3 = tuple[float, float, float]
Pose = tuple[float, float, float, float, float, float, float]
ReceiverBounds = tuple[Vector3, Vector3]


@dataclass(frozen=True)
class GeneratedUsdBodyState:
    """Composed physical link state, in world meters and radians."""

    prim_path: str
    pose_world: Pose
    linear_velocity: Vector3
    angular_velocity: Vector3
    bounds_world: tuple[Vector3, Vector3] | None = None

    @property
    def name(self) -> str:
        """Return the physical link name used by Isaac assets."""
        return self.prim_path.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class GeneratedUsdJointState:
    """Authored joint defaults, with angular values converted to radians."""

    prim_path: str
    position: float
    velocity: float
    kind: str | None = None
    limits: tuple[float, float] | None = None

    @property
    def name(self) -> str:
        """Return the physical joint name used by Isaac assets."""
        return self.prim_path.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class GeneratedUsdReceiverGeometry:
    """Scaled bounds or a diagnostic, used only for placement receivers."""

    bounds: ReceiverBounds | None = None
    error: str | None = None


@dataclass(frozen=True)
class GeneratedUsdInstance:
    """One physical instance, independently named from its registry UUID."""

    scene_name: str
    wrapper_path: str
    prim_path: str
    uuid: str
    spec_type: str
    usd_path: Path
    center_world: Vector3
    bounds_world: tuple[Vector3, Vector3]
    root_state: GeneratedUsdBodyState
    body_states: tuple[GeneratedUsdBodyState, ...]
    joint_states: tuple[GeneratedUsdJointState, ...]
    scaled_receiver: GeneratedUsdReceiverGeometry | None = None


@dataclass(frozen=True)
class GeneratedUsdSource:
    """A validated source file and its ordered scene instances."""

    usd_path: Path
    instances: tuple[GeneratedUsdInstance, ...]


def _vector3(values) -> Vector3:
    vector = float(values[0]), float(values[1]), float(values[2])
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("Source state and geometry must be finite")
    return vector


def _body_state(prim: Usd.Prim) -> GeneratedUsdBodyState:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    transform = Gf.Transform(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
    )
    position = _vector3(transform.GetTranslation())
    rotation = transform.GetRotation().GetQuat().GetNormalized()
    imaginary = _vector3(rotation.GetImaginary())
    real = float(rotation.GetReal())
    if not math.isfinite(real):
        raise ValueError(f"Non-finite source rotation: {prim.GetPath()}")
    body = UsdPhysics.RigidBodyAPI(prim)
    linear = body.GetVelocityAttr().Get()
    angular = body.GetAngularVelocityAttr().Get()
    return GeneratedUsdBodyState(
        prim_path=str(prim.GetPath()),
        pose_world=(*position, real, *imaginary),
        linear_velocity=_vector3(linear) if linear is not None else (0, 0, 0),
        angular_velocity=(
            _vector3([math.radians(value) for value in angular])
            if angular is not None
            else (0, 0, 0)
        ),
        bounds_world=_world_bounds(prim, required=False),
    )


def _physical_states(asset: Usd.Prim):
    from pxr import Usd, UsdPhysics

    bodies = tuple(
        _body_state(prim)
        for prim in Usd.PrimRange(asset)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    )
    if not bodies or len({body.name for body in bodies}) != len(bodies):
        raise ValueError(
            f"Missing or ambiguous source bodies: {asset.GetPath()}"
        )
    body_paths = {body.prim_path for body in bodies}
    children = set()
    joints = []
    for prim in Usd.PrimRange(asset):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        parents = joint.GetBody0Rel().GetTargets()
        child_paths = joint.GetBody1Rel().GetTargets()
        if parents and str(parents[0]) in body_paths:
            children.update(str(child) for child in child_paths)
        angular = prim.IsA(UsdPhysics.RevoluteJoint)
        if not angular and not prim.IsA(UsdPhysics.PrismaticJoint):
            continue
        kind = "angular" if angular else "linear"
        position = prim.GetAttribute(f"state:{kind}:physics:position").Get()
        velocity = prim.GetAttribute(f"state:{kind}:physics:velocity").Get()
        position = float(position) if position is not None else 0.0
        velocity = float(velocity) if velocity is not None else 0.0
        if not math.isfinite(position) or not math.isfinite(velocity):
            raise ValueError(
                f"Non-finite source joint state: {prim.GetPath()}"
            )
        lower = prim.GetAttribute("physics:lowerLimit").Get()
        upper = prim.GetAttribute("physics:upperLimit").Get()
        limits = None
        if (
            lower is not None
            and upper is not None
            and math.isfinite(lower)
            and math.isfinite(upper)
            and lower < upper
        ):
            limits = (
                (math.radians(lower), math.radians(upper))
                if angular
                else (lower, upper)
            )
        joints.append(
            GeneratedUsdJointState(
                prim_path=str(prim.GetPath()),
                position=math.radians(position) if angular else position,
                velocity=math.radians(velocity) if angular else velocity,
                kind=kind,
                limits=limits,
            )
        )
    roots = [body for body in bodies if body.prim_path not in children]
    if len(roots) != 1:
        raise ValueError(f"Ambiguous source root body: {asset.GetPath()}")
    if len({joint.name for joint in joints}) != len(joints):
        raise ValueError(f"Ambiguous source joint names: {asset.GetPath()}")
    return roots[0], bodies, tuple(joints)


def _world_bounds(
    prim: Usd.Prim, *, required: bool = True
) -> tuple[Vector3, Vector3] | None:
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [
            UsdGeom.Tokens.default_,
            UsdGeom.Tokens.render,
            UsdGeom.Tokens.proxy,
        ],
        useExtentsHint=False,
    )
    bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if bounds.IsEmpty():
        if not required:
            return None
        raise ValueError(f"Missing geometry: {prim.GetPath()}")
    lower = _vector3(bounds.GetMin())
    upper = _vector3(bounds.GetMax())
    return lower, upper


def _scaled_receiver_geometry(
    prim: Usd.Prim, pose: Pose
) -> GeneratedUsdReceiverGeometry | None:
    from pxr import Gf, Usd, UsdGeom

    time = Usd.TimeCode.Default()
    xform = UsdGeom.Xformable(prim)
    authored_to_world = xform.ComputeLocalToWorldTransform(time)
    rigid_to_world = Gf.Matrix4d(1.0)
    rigid_to_world.SetTransform(
        Gf.Rotation(Gf.Quatd(pose[3], Gf.Vec3d(*pose[4:]))),
        Gf.Vec3d(*pose[:3]),
    )
    residual = authored_to_world * rigid_to_world.GetInverse()
    linear = residual.ExtractRotationMatrix()
    axes = tuple(linear.GetRow(index) for index in range(3))
    lengths = tuple(axis.GetLength() for axis in axes)
    if any(not math.isfinite(length) or length <= 1e-8 for length in lengths):
        return GeneratedUsdReceiverGeometry(error="Degenerate USD scale")
    determinant = linear.GetDeterminant()
    if not math.isfinite(determinant) or determinant == 0.0:
        return GeneratedUsdReceiverGeometry(error="Degenerate USD scale")
    if determinant < 0.0:
        return GeneratedUsdReceiverGeometry(error="Mirrored USD scale")

    tolerance = 1e-6
    if any(
        abs(Gf.Dot(axes[left], axes[right]))
        > tolerance * lengths[left] * lengths[right]
        for left, right in ((0, 1), (0, 2), (1, 2))
    ):
        return GeneratedUsdReceiverGeometry(error="Sheared USD scale")
    if all(abs(length * length - 1.0) <= tolerance for length in lengths):
        legacy_scale = next(
            (
                op.Get(time)
                for op in xform.GetOrderedXformOps()
                if op.GetOpType() == UsdGeom.XformOp.TypeScale
            ),
            (1.0, 1.0, 1.0),
        )
        if legacy_scale is not None and tuple(legacy_scale) == (1.0, 1.0, 1.0):
            return None

    bbox = xform.ComputeUntransformedBound(time, UsdGeom.Tokens.default_)
    bbox.Transform(residual)
    extent = bbox.ComputeAlignedRange()
    if extent.IsEmpty():
        return GeneratedUsdReceiverGeometry(error="Empty scaled bounds")
    try:
        bounds = _vector3(extent.GetMin()), _vector3(extent.GetMax())
    except ValueError:
        return GeneratedUsdReceiverGeometry(error="Non-finite scaled bounds")
    return GeneratedUsdReceiverGeometry(bounds=bounds)


def _read_instance(
    wrapper: Usd.Prim, source_path: Path
) -> GeneratedUsdInstance:
    from pxr import Usd, UsdPhysics

    metadata = wrapper.GetCustomDataByKey("sceneGeneration")
    required = ("uuid", "usd_path", "spec_type")
    if not isinstance(metadata, dict) or any(
        not isinstance(metadata.get(name), str) or not metadata[name].strip()
        for name in required
    ):
        raise ValueError(
            f"Invalid scene-generation metadata: {wrapper.GetPath()}"
        )
    spec_type = metadata["spec_type"]
    if spec_type not in {"usd.rigid_object", "usd.articulation"}:
        raise ValueError(f"Unsupported metadata spec_type: {spec_type}")
    asset = wrapper.GetChild("Asset")
    if not asset:
        raise ValueError(f"Missing physical root beneath {wrapper.GetPath()}")
    schema = (
        UsdPhysics.RigidBodyAPI
        if spec_type == "usd.rigid_object"
        else UsdPhysics.ArticulationRootAPI
    )
    roots = [prim for prim in Usd.PrimRange(asset) if prim.HasAPI(schema)]
    if len(roots) != 1:
        raise ValueError(
            f"Expected one physical root for {wrapper.GetPath()}, "
            f"found {len(roots)}"
        )
    bounds = _world_bounds(asset)
    assert bounds is not None
    center = _vector3(
        [(lower + upper) * 0.5 for lower, upper in zip(*bounds, strict=True)]
    )
    root_state, body_states, joint_states = _physical_states(asset)
    asset_path = Path(metadata["usd_path"]).expanduser()
    if not asset_path.is_absolute():
        asset_path = source_path.parent / asset_path
    return GeneratedUsdInstance(
        scene_name=f"objects/{wrapper.GetName()}",
        wrapper_path=str(wrapper.GetPath()),
        prim_path=str(roots[0].GetPath()),
        uuid=metadata["uuid"],
        spec_type=spec_type,
        usd_path=asset_path.resolve(),
        center_world=center,
        bounds_world=bounds,
        root_state=root_state,
        body_states=body_states,
        joint_states=joint_states,
        scaled_receiver=(
            _scaled_receiver_geometry(roots[0], root_state.pose_world)
            if spec_type == "usd.rigid_object"
            else None
        ),
    )


def read_generated_usd(usd_path: str | Path) -> GeneratedUsdSource:
    """Read the generated source format without spawning or saving a stage."""
    from pxr import Usd, UsdGeom

    path = Path(usd_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"Cannot open generated USD: {path}")
    errors = [
        error
        for prim in stage.TraverseAll()
        for error in prim.GetPrimIndex().localErrors
    ]
    if errors:
        raise ValueError(f"USD composition failed for {path}: {errors}")
    if (
        UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z
        or UsdGeom.GetStageMetersPerUnit(stage) != 1.0
    ):
        raise ValueError("Generated USD must use Z-up and meter units")
    world = stage.GetDefaultPrim()
    objects = stage.GetPrimAtPath("/World/Objects")
    if not world or str(world.GetPath()) != "/World" or not objects:
        raise ValueError("Generated USD requires /World and /World/Objects")
    instances = tuple(
        _read_instance(wrapper, path) for wrapper in objects.GetChildren()
    )
    if not instances:
        raise ValueError("Generated USD must contain scene object instances")
    roots = [instance.prim_path for instance in instances]
    if len(roots) != len(set(roots)):
        raise ValueError("Generated USD contains duplicate physical entities")
    return GeneratedUsdSource(usd_path=path, instances=instances)
