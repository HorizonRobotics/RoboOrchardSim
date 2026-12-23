# RoboLab scenegen provenance and migration boundary

Source checkout: RoboLab revision `9cce00cadd5dc575fd2b8ea3836f5bdcde574229`.
Runtime does not require that checkout or its asset catalog.

| Local file | Original source | Changes |
| --- | --- | --- |
| `core/predicates.py` | `robolab/scene_gen/llm_scene_gen/predicates.py` | None |
| `core/spatial_solver.py` | Same directory, same filename | Absolute predicate import; injectable local RNG |
| `core/physical_solver.py` | Same directory, same filename | Absolute import; injectable local RNG; layout algorithm retained; runtime methods and unused path arguments removed |
| `core/feedback_system.py` | Same directory, same filename | Absolute predicate import only |
| `.agents/skills/scene-generation/SKILL.md` | `skills/robolab-scenegen/SKILL.md` | Registry identity/query/geometry/background and necessary import/path/launch replacements |
| Skill `references/` | `skills/robolab-scenegen/references/` | Same asset/background/path adaptation; original predicate descriptions retained |

The solver Python files carry NVIDIA copyright and Apache-2.0 SPDX notices.
The original Skill declares **CC-BY-NC-4.0**, authored by NVIDIA. The Skill and
adapted references retain that separate attribution/license; they are not
relabelled Apache-2.0. Other local adapters are repository code.

## Necessary differences

- The numerical core and runtime live in one feature package. `core/solver.py`
  combines numerical geometry and two-stage solving; `runtime/scene_builder.py`
  combines Registry adaptation, USD measurement and scene construction. Runtime
  may import core, never the reverse; no pipeline implementation is retained.
- Solvers use local `random.Random` instances rather than the process-global
  RNG. Pass `rng=random.Random(seed)` for reproducible local placement. Explicit
  facing predicates precede random defaults; explicit base yaw is retained.
  These corrections can change the upstream random draw order. Physics
  validation/settling are standalone runtime functions, not solver methods.
- AssetRegistry `query`, `get_meta`, `build_spec` replace object catalog/scanning.
  Existing rigid/articulation builders, init state and spawners remain owners of
  physical configuration. No Registry/Resolver schema or selection change.
- Geometry is in the actual configured stage frame, including noncentered roots
  and effective scale. RoomTableScene replaces RoboLab fixtures; table height
  is measured. Export preserves solved z/rotation and writes physical overrides.
- The Skill example no longer ignores physical-solver failure, overwrites
  solved physical z, or discards yaw. Missing objects are errors, not omissions.
- Support and container geometry retain the upstream approximations. Support
  and containment placements wait for their dependencies, so acyclic stacks
  do not require sorted object inputs. Unresolved dependencies return failure.
  `place-anywhere` uses measured table bounds and rotated footprints, rejecting
  infeasible or occupied placements instead of reporting success.
  Standalone physical-solver callers retain a default centered table extent.
  Runtime validation tracks actual physical body/link positions, using the
  original maximum displacement default (0.02m). Missing apps, missing objects
  and execution errors cannot report success. There is no independent
  AABB/stable-window acceptance framework.
- The local runtime uses the existing launcher/context with USD updates enabled
  (no Fabric-only saved poses). Public physical state is captured before stop,
  then all body/link poses and scalar revolute/prismatic joint initialization
  are authored. Existing world-fixed joint frames move with aggregate placement;
  fixed-root is not implemented as joint locking. Unsupported shapes error.
- Layer-stack export retains asset references and authored physical opinions.
  Settling and screenshot errors propagate; files are not completed by markers.
- The Skill’s ask/name/duplicate/failure/settle/screenshot/display ordering is
  retained. RoboLab-only taskgen/demo references are identified as unavailable,
  not replaced with a new task-consumer workflow.

## Explicitly not migrated or added

No robot/task construction, scene_source/role bridge, evaluator/synthesis
special case, generalized EnvBuilder, scene.json/context publication,
fingerprints/config hashes, strict replay or joint-operation planning.

Maintained regression tests assert numerical behavior directly through the
public solver API, including relative placement, stacking, shelf metadata,
container-mouth packing and random-source isolation. They do not require a
separate RoboLab checkout; migration-only source comparisons are not retained.
