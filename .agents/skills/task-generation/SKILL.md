---
name: task-generation
description: >
  Use when a user wants reusable RoboOrchard task YAMLs from an existing
  scene-generation USDA and complete natural-language instructions, including
  pick_category, place_a2b, sorting, exclusion and ordered composite tasks.
---

# Generate task YAML from an existing scene

Deliver one new task YAML per complete instruction and a direct evaluation
snippet. Never generate or modify the scene, edit existing tasks or evaluation
files, read or write task indexes, or run evaluation. Do not use previous task
bindings, reference YAMLs, screenshots or filenames to identify objects.

## Collect inputs and check the scene

Ask only for missing information, one question at a time, in the conversation
language. If already provided, proceed without asking again:

1. Existing scene-generation `.usda` path.
2. Complete instruction, or a top-level numbered list of complete instructions.
   Do not ask the user to write a node queue. Preserve repeated items and their
   source text, excluding list markers and structural indentation. Wrapped
   lines, sentences and actions within an item do not create new tasks.
3. Explicit robot choice: `panda_droid` or `dualarm_piperx`. Never infer or
   substitute a robot.
4. A new YAML filename for one task, or an output directory for a batch.

Resolve shared errors and unclear task boundaries before publishing anything.
Use the existing Isaac Python environment and original Registry. Set `TMPDIR`,
`TMP` and `TEMP` to the absolute workspace `.tmp/` directory. Create a fresh
run directory there for evidence, candidates and logs. Use `--asset-root`
or `ORCHARD_ASSET_LIBRARY`; add `--asset-index` to every command if needed.
This is the asset Registry, not a task index. Do not install or repair Isaac.

```bash
<PYTHON> examples/manipulation-app/scripts/generate_task.py inspect --usd <scene.usda> --asset-root <library> --output .tmp/<run>/inspection.json
```

Check the selected robot against `embodiments`. Use actual instances, tags,
categories, attributes, world bounds, parts, joint positions and operation
metadata from inspection. Stop the batch if shared inputs are invalid.

## Select one type per instruction

Respect an explicit supported type; never silently switch. Otherwise use
the first applicable rule below. Treat a full
pick-and-place as **one** operation even if phrased as “pick up, then place”.

1. `exclusion`: positive placement or joint goals plus forbidden lifts or
   required joint intervals at every evaluated step. Forbidden lifts do not
   enforce zero contact or displacement. An excluded joint may move within
   its interval; use `joint_goals` for final-state targets.
2. `composite`: ordered or dependent operations expressible with existing
   `place_a2b` and `affordance` nodes. Explicit single-node requests are OK.
3. `sorting`: multiple item/receiver pairs, final results only, no order.
4. `place_a2b`: one pick-and-place, including attribute or spatial selection.
5. `pick_category`: lift only, including a target identified by its use.

In object placement instructions, treat “except X” (除 X 以外) as a forbidden
lift by default. Remove X from `placements` and put X in `exclude.objects`.
Choose `exclusion` even with just one remaining placement. Mere omission is
not a ban. Respect explicit permissions and placement-only exceptions.

Only when the user requests the **non-target lift ban** (补集禁抓) for an
“all ... except X” placement, include other non-targets too. Within the
specified scope (the scene by default), collect `usd.rigid_object` instances
tagged `is_graspable`, excluding `is_container` instances and receivers.
Subtract all placement targets and explicitly permitted lifts by instance,
not category. Merge with explicit bans, deduplicate, and write queries for
`exclude.objects`.
Check the resolved set and report any added bans. Clarify ambiguous scope,
membership or conflicting constraints. Never apply this convention to joint
exceptions or ordinary sorting and placement.

For “put all fruit except the banana on the plate”, a nearby graspable milk
carton is unrestricted by default. With the non-target lift ban, exclude
both the banana and the carton, not the plate.

Require every constraint to be scored, with one narrow exception: for
`sorting` or `exclusion` placements, an incidental request to leave a
background object or receiver as it is may be instruction-only when the
benchmark cannot check it. Keep the entire instruction, encode all supported
goals and report each unscored object and requirement with the output. Never
substitute a lift ban for keeping something in place. If preservation is the
main goal or the user requires it to be checked, do not publish a partial task.

Reject other unsupported types, actions and combinations (e.g. ordered
placement plus forbidden lifts). Never add ordering to sorting, convert
exclusions into actions or invent a replacement task.

## Write a temporary candidate

Use this envelope for every type. Supply an absolute scene path or one
relative to the candidate. `record` is optional. Pass the type to the CLI,
not in the top-level YAML. Do not write final bindings or `instruction_mode`.

```yaml
scene:
  type: generated_usd
  params: {usd_path: /path/to/scene.usda}
embodiment: {type: panda_droid}
task:
  params:
    instruction: Put the cup nearest the tray on the tray.
    role_queries:
      pick: {category: cup, selector: nearest, reference: {category: tray}}
      place: {category: tray}
```

### Native queries

Keep the complete source wording in `task.params.instruction`. Interpret
purpose and group membership using scene evidence; the script verifies facts,
not language. For example, use `{category: sponge}` for wiping only if justified
and unambiguous. If a cloth also fits, ask rather than guessing. Only query
`scene_name` when the user explicitly names or confirms an instance.

- Filter by exact `category` and/or `attributes: {color: red, shape: round,
  material: metal}` using the Registry values. Single roles must be unique.
- World axes: left +Y, front +X, up +Z. Selectors: `leftmost`, `rightmost`,
  `frontmost`, `backmost`, `nearest`, `farthest`, `between`, `tallest`,
  `shortest`, `smallest`, `largest`. Do not assume a screen-relative frame.
- `nearest`/`farthest` take one unique `reference` query, excluding it from
  3D center distance ranking. `between` also needs `second_reference`; the
  XY center must project inside the segment, which must intersect the XY box.
- Height means world Z extent, not elevation. For size, specify a justified
  world bounding-box `metric`: `volume`, `footprint` or `longest_side`.
  Clarify if reasonable metrics disagree and the instruction does not decide.
- `pick_category` uses only `role_queries.pick`; `place_a2b` requires both
  roles as in the example. For `sorting`, replace `role_queries` with
  `placements` as below. Only use `many: true` for an explicitly requested
  whole set of items or exclusions. Use separate queries for distinct groups.

```yaml
placements:
  - item: {category: cup, many: true}
    receiver: {category: tray}
  - item: {category: apple}
    receiver: {category: bowl}
```

For `exclusion` use `placements` and/or `joint_goals`, plus nonempty `exclude`.
Use exact inspected `semantic_name` on the uniquely selected articulation.
For each joint, give exactly one of:

- `state: open` or `state: closed` for standard open/close requests. The
  resolver uses `joint_kind`, `joint_limits` and both operations to compute
  the range. Opening follows the target fraction toward the open endpoint
  (5 mm extra for slides). Closing allows ±1 cm or ±0.0873 rad about the
  closed endpoint. Never assume that zero means closed.
- `position_range` in meters or radians for an independently justified
  interval, such as explicit user bounds. Never guess missing tolerances.

For “open all drawers except the bottom one”, verify the bottom drawer is
closed before requesting that it stay closed. For “close all open doors and
drawers except the top drawer”, skip already closed parts and verify the top
drawer is open. Check excluded initial positions against the resolved ranges.
If the state, direction or applicable interval is unclear, ask or skip.
Example fields under `task.params`, in addition to the instruction:

```yaml
joint_goals:
  - object: {category: cabinet}
    semantic_name: lower drawer
    state: open
exclude:
  joints:
    - object: {category: cabinet}
      semantic_name: upper drawer
      state: closed
```

### Composite queries

Accept any source language. Keep the original separately. Preserve English
wording in `full_instruction`; otherwise translate the complete instruction
into English, retaining all actions, order, references and constraints. Never
concatenate nodes to reconstruct it. Write every node `instruction` in English
in both modes. Use requested templates from the instruction registry without
losing source constraints. Let the compiler collapse whitespace; do not decode
literal backslash sequences or normalize unrelated fields.

Replace the native `task.params` with the existing composite form:

```yaml
full_instruction: Open the top drawer and put the left banana in it.
subtask_queue:
  - id: open
    task_type: affordance
    instruction: Open the top drawer.
    role_queries:
      primary:
        object: {category: cabinet}
        part: {kind: drawer, selector: top}
        operation: open
  - id: place
    task_type: place_a2b
    instruction: Put the left banana in the top drawer.
    role_queries:
      pick: {object: {category: banana, selector: left}}
      place: {previous: {step_id: open, role_id: primary}}
```

Keep restricted composite queries; native selectors do not extend them.
Use `previous` for repeated identities. Specify the current operation for
affordance, not for a receiver body. Never guess joint indices. See sections
3 and 11 of `docs/feature/specs/2026-11-06-composite-scene-task-evaluation-design.zh-CN.md`.

## Resolve, review, publish

Process items in input order with separate files. Run `resolve` first:

```bash
<PYTHON> examples/manipulation-app/scripts/generate_task.py resolve --task-type <type> --candidate .tmp/<run>/<n>.yaml --asset-root <library> --output .tmp/<run>/<n>.json
```

Review the complete source against resolved wording, roles, every pair,
order and exclusions. Check both English instruction levels for composite.
Never bypass validation. Generate from the reviewed **candidate**, not the
JSON snapshot. The script rereads the scene and rebuilds the configuration.

```bash
<PYTHON> examples/manipulation-app/scripts/generate_task.py generate --task-type <type> --candidate .tmp/<run>/<n>.yaml --asset-root <library> --output <new.yaml>
```

For a batch replace `--output <new.yaml>` with `--output <directory>
--item-number <n>`. Count from 1 by input order, never renumber after errors.
Item 3 becomes `task_0003.yaml` with key `task_0003`. Never overwrite files.
For one task clarify ambiguity, missing evidence, conflict or path collision
before publishing. For a batch record the original item number, instruction,
stage and reason, skip that item and continue independent later items.

Report counts, successful paths and types, failures and any unscored clauses
by item. Distinguish configuration validity from evaluation coverage. Show one `tasks`
mapping combining **only** successful entries printed by `generate`. Do not
ask for a mode. Only composite snippets include `instruction_mode: full` by
default; pass `--instruction-mode subtask` only when explicitly requested.
The mode changes only the evaluation snippet. Optional `subtask_max_steps`
has one entry per node; `null` means no local limit. Do not edit evaluation
configs. Explain that config validation does not guarantee reachability or
task success.
