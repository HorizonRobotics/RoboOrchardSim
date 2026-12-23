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

"""Robot-free USD construction with the existing scene and asset spawners."""

from __future__ import annotations
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robo_orchard_sim.asset_manager.registry.types import (
    ARTICULATION_SPEC_TYPE,
    RIGID_OBJECT_SPEC_TYPE,
    AssetMeta,
)
from robo_orchard_sim.scene_generation.core.solver import (
    Bounds,
    root_pose,
    solve_layout,
)

if TYPE_CHECKING:
    from robo_orchard_sim.asset_manager.registry.registry import AssetRegistry


MIN_OBJECT_X = 0.2


@dataclass
class SelectedAsset:
    """One named instance, independent from its reusable Registry identity."""

    name: str
    meta: AssetMeta
    cfg: Any


def validate_objects(objects: list[dict]) -> list[dict]:
    """Validate the original object list with Registry UUID selection."""
    if not isinstance(objects, list) or not objects:
        raise ValueError("Scene objects must be a non-empty list")
    names = set()
    for item in objects:
        if not isinstance(item, dict):
            raise ValueError("Each object needs a name and uuid")
        name, uuid = item.get("name"), item.get("uuid")
        if not isinstance(name, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", name
        ):
            raise ValueError(f"Invalid instance name: {name!r}")
        if name in names:
            raise ValueError(f"Duplicate instance name: {name}")
        names.add(name)
        if not isinstance(uuid, str) or not uuid.strip():
            raise ValueError(f"Object {name} requires a Registry uuid")
        unexpected = set(item) - {"name", "uuid", "scale"}
        if unexpected:
            raise ValueError(
                f"Unknown object fields for {name}: {sorted(unexpected)}"
            )
        if "scale" in item:
            scale = item["scale"]
            if (
                not isinstance(scale, (list, tuple))
                or len(scale) != 3
                or any(
                    not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0
                    for value in scale
                )
            ):
                raise ValueError(
                    f"Invalid scale for {name}: "
                    "use three positive finite factors"
                )
    return objects


def resolve_assets(
    registry: AssetRegistry, objects: list[dict]
) -> list[SelectedAsset]:
    """Build selected instances using the Registry public type dispatch."""
    result = []
    for item in validate_objects(objects):
        name = item["name"]
        meta = registry.get_meta(item["uuid"])
        if not Path(meta.usd_path).is_file():
            raise FileNotFoundError(
                f"Missing USD for {meta.uuid}: {meta.usd_path}"
            )
        if meta.spec_type not in (
            RIGID_OBJECT_SPEC_TYPE,
            ARTICULATION_SPEC_TYPE,
        ):
            raise ValueError(f"Unsupported scene asset type: {meta.spec_type}")
        config = {}
        if "scale" in item:
            if meta.spec_type == ARTICULATION_SPEC_TYPE and tuple(
                item["scale"]
            ) != (1, 1, 1):
                raise ValueError(
                    f"Additional articulation scale is unsupported: {name}"
                )
            if meta.spec_type == RIGID_OBJECT_SPEC_TYPE:
                config["scale"] = tuple(item["scale"])
        spec = registry.build_spec(
            meta, name=name, role="object", config=config
        )
        cfg = spec.to_isaac_cfg()
        if cfg.spawn is None:
            raise ValueError(f"Asset has no spawner: {name}")
        if meta.spec_type == ARTICULATION_SPEC_TYPE and spec.scale not in (
            None,
            (1, 1, 1),
        ):
            raise ValueError(
                f"ObjectSpec articulation scale is unsupported: {name}"
            )
        result.append(SelectedAsset(name, meta, cfg))
    return result


def measure_bounds(prim, relative_to=None) -> Bounds:
    """Measure composed geometry without applying units or scaling twice."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=False,
    )
    bound = (
        cache.ComputeWorldBound(prim)
        if relative_to is None
        else cache.ComputeRelativeBound(prim, relative_to)
    ).ComputeAlignedRange()
    return Bounds(tuple(bound.GetMin()), tuple(bound.GetMax()))


def check_output(path, *, replace=False) -> Path:
    """Protect existing files before simulator startup or scene changes."""
    path = Path(path).expanduser().absolute()
    if path.suffix.lower() not in (".usd", ".usda"):
        raise ValueError("Scene output must be .usd or .usda")
    if not replace and (path.exists() or path.is_symlink()):
        raise FileExistsError(path)
    return path


def check_settle_outputs(
    source, output=None, *, screenshot=None, replace=False
) -> tuple[Path, Path | None, Path | None]:
    """Protect settle paths; replace authorizes only in-place USD saving."""
    source = Path(source).expanduser().resolve(strict=True)
    output = (
        Path(output).expanduser().absolute() if output is not None else None
    )
    screenshot = (
        Path(screenshot).expanduser().absolute()
        if screenshot is not None
        else None
    )
    canonical_output = output.resolve() if output is not None else None
    canonical_screenshot = (
        screenshot.resolve() if screenshot is not None else None
    )
    if screenshot is not None and canonical_screenshot in (
        source,
        canonical_output,
    ):
        raise ValueError("Screenshot paths conflict with input or output USD")
    if output is not None:
        check_output(output, replace=replace and canonical_output == source)
    if screenshot is not None and (
        screenshot.exists() or screenshot.is_symlink()
    ):
        raise FileExistsError(screenshot)
    return source, canonical_output, canonical_screenshot


def save_stage(stage, output, *, replace=False) -> Path:
    """Save layer/physics opinions, retaining asset references."""
    from pxr import UsdUtils

    output = check_output(output, replace=replace)
    content = UsdUtils.FlattenLayerStack(stage).ExportToString()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w" if replace else "x", encoding="utf-8") as stream:
        stream.write(content)
    return output


@contextmanager
def simulation_stage(app, *, scene=None, device="cuda:0", scene_path=None):
    """Own one stage and stepping context, never a second application."""
    import omni.usd
    from pxr import PhysxSchema, UsdGeom, UsdPhysics

    from robo_orchard_sim.ext.sim.context import SimulationContextManager
    from robo_orchard_sim.orchard_env.scene.room_table_scene import (
        RoomTableScene,
    )

    if app is None:
        raise RuntimeError("A running Isaac application is required")
    scene = scene if scene is not None else RoomTableScene()
    context = omni.usd.get_context()
    if scene_path is None:
        if not context.new_stage():
            raise RuntimeError("Could not create USD stage")
    elif not context.open_stage(str(Path(scene_path).resolve())):
        raise RuntimeError(f"Could not open USD scene: {scene_path}")
    try:
        stage = context.get_stage()
        if stage is None:
            raise RuntimeError("USD stage is unavailable")
        if scene_path is None:
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
            stage.SetDefaultPrim(world)
        elif (
            UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z
            or UsdGeom.GetStageMetersPerUnit(stage) != 1.0
        ):
            raise ValueError("Scene runtime requires Z-up, meter-unit USD")
        cfg = scene.get_sim_cfg().copy()
        cfg.device = device
        cfg.use_fabric = False
        if scene_path is not None:
            physics = [
                prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)
            ]
            if len(physics) != 1:
                raise ValueError("Scene requires one existing physics scene")
            rate = (
                PhysxSchema.PhysxSceneAPI(physics[0])
                .GetTimeStepsPerSecondAttr()
                .Get()
            )
            if not rate or rate <= 0:
                raise ValueError("Scene physics rate must be positive")
            cfg.physics_prim_path = str(physics[0].GetPath())
            cfg.dt = 1.0 / rate
            cfg.render_interval = max(
                1, round(rate / stage.GetTimeCodesPerSecond())
            )
        with SimulationContextManager(cfg) as simulation:
            try:
                yield stage, simulation, scene
            finally:
                simulation.stop()
    finally:
        context.close_stage()


def spawn_background(stage, scene) -> Bounds:
    """Reuse RoomTableScene assets and derive the actual world tabletop."""
    table = None
    for group in scene.get_assets_cfg().values():
        for name, cfg in group.items():
            path = cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/Background")
            if cfg.spawn is None:
                raise ValueError(f"Background asset has no spawner: {name}")
            prim = cfg.spawn.func(
                path,
                cfg.spawn,
                translation=cfg.init_state.pos,
                orientation=cfg.init_state.rot,
            )
            if name == "table":
                table = prim
    if table is None:
        raise ValueError("Background must provide a table")
    return measure_bounds(table)


def set_world_pose(prim, pose):
    """Author a physical body pose without losing its composed scale."""
    from pxr import Gf, Usd, UsdGeom

    xform = UsdGeom.Xformable(prim)
    transform = Gf.Transform(
        xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    )
    transform.SetTranslation(Gf.Vec3d(*pose[:3]))
    transform.SetRotation(Gf.Rotation(Gf.Quatd(pose[3], Gf.Vec3d(*pose[4:7]))))
    parent = xform.ComputeParentToWorldTransform(Usd.TimeCode.Default())
    xform.MakeMatrixXform().Set(transform.GetMatrix() * parent.GetInverse())


def capture_asset_state(stage, model, *, articulated=False):
    """Read public physical link and joint state before stopping simulation."""
    from pxr import Usd, UsdPhysics

    if not model.is_initialized:
        raise RuntimeError(
            f"Asset failed to initialize: {model.cfg.prim_path}"
        )
    if not articulated:
        return [
            (
                model.root_physx_view.prim_paths[0],
                model.data.root_link_pose_w[0].tolist(),
            )
        ], []
    root = stage.GetPrimAtPath(model.cfg.prim_path)
    bodies = {}
    joints = {}
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            if prim.GetName() in bodies:
                raise ValueError(
                    "Ambiguous articulation body names are unsupported"
                )
            bodies[prim.GetName()] = str(prim.GetPath())
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(
            UsdPhysics.PrismaticJoint
        ):
            if prim.GetName() in joints:
                raise ValueError(
                    "Ambiguous articulation joint names are unsupported"
                )
            joints[prim.GetName()] = prim
    poses = model.data.body_link_pose_w[0].tolist()
    body_state = [
        (bodies[name], pose)
        for name, pose in zip(model.body_names, poses, strict=True)
    ]
    joint_state = []
    for name, value in zip(
        model.joint_names, model.data.joint_pos[0].tolist(), strict=True
    ):
        if name not in joints:
            raise ValueError(f"Cannot persist articulation joint: {name}")
        prim = joints[name]
        angular = prim.IsA(UsdPhysics.RevoluteJoint)
        joint_state.append((str(prim.GetPath()), angular, value))
    return body_state, joint_state


def author_asset_state(stage, snapshots):
    """Persist physical links and joint state, not just outer Xforms."""
    import math

    from pxr import PhysxSchema

    bodies = [body for body_state, _ in snapshots for body in body_state]
    for path, pose in sorted(bodies, key=lambda item: item[0].count("/")):
        set_world_pose(stage.GetPrimAtPath(path), pose)
    for _, joint_state in snapshots:
        for path, angular, position in joint_state:
            state = PhysxSchema.JointStateAPI.Apply(
                stage.GetPrimAtPath(path), "angular" if angular else "linear"
            )
            state.CreatePositionAttr(
                math.degrees(position) if angular else position
            )
            state.CreateVelocityAttr(0.0)


def place_world_anchors(root):
    """Move existing world-fixed joint frames with the placed articulation."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdPhysics.FixedJoint):
            continue
        joint = UsdPhysics.FixedJoint(prim)
        body0, body1 = (
            joint.GetBody0Rel().GetTargets(),
            joint.GetBody1Rel().GetTargets(),
        )
        if bool(body0) == bool(body1):
            continue
        connected = body1 if body1 else body0
        body = prim.GetStage().GetPrimAtPath(connected[0])
        if not body or not body.GetPath().HasPrefix(root.GetPath()):
            raise ValueError(
                f"Unsupported external articulation anchor: {prim.GetPath()}"
            )
        position = (
            joint.GetLocalPos1Attr().Get()
            if body1
            else joint.GetLocalPos0Attr().Get()
        )
        rotation = (
            joint.GetLocalRot1Attr().Get()
            if body1
            else joint.GetLocalRot0Attr().Get()
        )
        frame = Gf.Matrix4d().SetRotate(Gf.Quatd(rotation))
        frame.SetTranslateOnly(Gf.Vec3d(position))
        world = frame * UsdGeom.Xformable(body).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        transform = Gf.Transform(world)
        if body1:
            joint.CreateLocalPos0Attr(Gf.Vec3f(transform.GetTranslation()))
            joint.CreateLocalRot0Attr(
                Gf.Quatf(transform.GetRotation().GetQuat())
            )
        else:
            joint.CreateLocalPos1Attr(Gf.Vec3f(transform.GetTranslation()))
            joint.CreateLocalRot1Attr(
                Gf.Quatf(transform.GetRotation().GetQuat())
            )


def effective_asset_bounds(wrapper, item) -> Bounds:
    """Reuse valid effective rigid cfg bounds; measure ambiguous frames."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cfg = item.cfg
    if (
        item.meta.spec_type != ARTICULATION_SPEC_TYPE
        and cfg.aabb_min is not None
        and cfg.aabb_max is not None
    ):
        try:
            box = Bounds(cfg.aabb_min, cfg.aabb_max)
        except ValueError:
            return measure_bounds(wrapper, wrapper)
        source = Usd.Stage.Open(item.meta.usd_path)
        asset = wrapper.GetChild("Asset")
        transform = Gf.Transform(
            UsdGeom.Xformable(asset).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
        )
        expected_scale = cfg.spawn.scale or (1.0, 1.0, 1.0)
        if (
            asset.HasAPI(UsdPhysics.RigidBodyAPI)
            and UsdGeom.GetStageMetersPerUnit(source) == 1.0
            and UsdGeom.GetStageUpAxis(source) == UsdGeom.Tokens.z
            and all(
                math.isclose(actual, expected, rel_tol=1e-6)
                for actual, expected in zip(
                    transform.GetScale(), expected_scale, strict=True
                )
            )
        ):
            transform.SetScale(Gf.Vec3d(1.0))
            parent = UsdGeom.Xformable(wrapper).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            aligned = Gf.BBox3d(
                Gf.Range3d(Gf.Vec3d(*box.lower), Gf.Vec3d(*box.upper)),
                transform.GetMatrix() * parent.GetInverse(),
            ).ComputeAlignedRange()
            return Bounds(tuple(aligned.GetMin()), tuple(aligned.GetMax()))
    return measure_bounds(wrapper, wrapper)


def validate_generated_placement(stage):
    """Require every object to clear the reserved world-origin region."""
    for prim in stage.GetPrimAtPath("/World/Objects").GetChildren():
        lower_x = measure_bounds(prim).lower[0]
        if lower_x <= MIN_OBJECT_X:
            raise ValueError(
                f"Object {prim.GetPath()} must lie entirely beyond world X > "
                f"{MIN_OBJECT_X:g} m; bounding-box min_x={lower_x:g}"
            )


def build_scene(
    app, registry, request: dict, output, *, scene=None, device="cuda:0"
):
    """Build USD from original objects/predicates and Registry assets."""
    from isaaclab.sim.schemas import define_mass_properties
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    output = check_output(output)
    extra = set(request) - {"objects", "predicates", "object_metadata"}
    if extra:
        raise ValueError(f"Unknown scene input fields: {sorted(extra)}")
    selected = resolve_assets(registry, request.get("objects", []))
    with simulation_stage(app, scene=scene, device=device) as (
        stage,
        simulation,
        _scene,
    ):
        table = spawn_background(stage, _scene)
        models = []
        for item in selected:
            wrapper = UsdGeom.Xform.Define(
                stage, f"/World/Objects/{item.name}"
            )
            wrapper.GetPrim().SetCustomDataByKey(
                "sceneGeneration",
                {
                    "uuid": item.meta.uuid,
                    "usd_path": item.meta.usd_path,
                    "spec_type": item.meta.spec_type,
                },
            )
            cfg = item.cfg.copy()
            cfg.prim_path = str(wrapper.GetPath()) + "/Asset"
            models.append(cfg.class_type(cfg))
            if (
                item.meta.spec_type != ARTICULATION_SPEC_TYPE
                and cfg.spawn.mass_props is not None
            ):
                bodies = [
                    prim
                    for prim in Usd.PrimRange(
                        stage.GetPrimAtPath(cfg.prim_path)
                    )
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI)
                ]
                if len(bodies) != 1:
                    raise ValueError(
                        f"Rigid asset requires one physical body: {item.name}"
                    )
                define_mass_properties(
                    str(bodies[0].GetPath()), cfg.spawn.mass_props, stage
                )
        simulation.reset()
        for item, model in zip(selected, models, strict=True):
            if not model.is_initialized:
                raise RuntimeError(f"Asset failed to initialize: {item.name}")
            model.write_root_pose_to_sim(model.data.default_root_state[:, :7])
            if item.meta.spec_type == ARTICULATION_SPEC_TYPE:
                model.write_joint_state_to_sim(
                    model.data.default_joint_pos, model.data.default_joint_vel
                )
            model.update(0.0)
        simulation.forward()
        snapshots = [
            capture_asset_state(
                stage,
                model,
                articulated=item.meta.spec_type == ARTICULATION_SPEC_TYPE,
            )
            for item, model in zip(selected, models, strict=True)
        ]
        simulation.stop()
        author_asset_state(stage, snapshots)
        bounds = {}
        for item in selected:
            prim = stage.GetPrimAtPath(f"/World/Objects/{item.name}")
            bounds[item.name] = effective_asset_bounds(prim, item)
        table_bounds = (
            table.lower[0],
            table.upper[0],
            table.lower[1],
            table.upper[1],
        )
        states = solve_layout(
            {name: box.dimensions for name, box in bounds.items()},
            request.get("predicates", []),
            table_bounds,
            object_metadata=request.get("object_metadata"),
            min_object_x=MIN_OBJECT_X,
        )
        for name, state in states.items():
            position, rotation = root_pose(
                (state.x, state.y, state.z + table.upper[2]),
                bounds[name].center,
                yaw=state.yaw,
                pitch=state.pitch or 0.0,
                roll=state.roll or 0.0,
            )
            xform = UsdGeom.Xformable(
                stage.GetPrimAtPath(f"/World/Objects/{name}")
            )
            xform.AddTranslateOp().Set(Gf.Vec3d(*position))
            xform.AddOrientOp().Set(
                Gf.Quatf(rotation[0], Gf.Vec3f(*rotation[1:]))
            )
            place_world_anchors(xform.GetPrim())
        validate_generated_placement(stage)
        return save_stage(stage, output)
