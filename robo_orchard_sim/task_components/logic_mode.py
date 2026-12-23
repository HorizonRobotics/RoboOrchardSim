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

"""Logic OR / NOT sampling and target resolution helpers."""

from __future__ import annotations
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Sequence

if TYPE_CHECKING:
    from robo_orchard_sim.orchard_env.assets import ObjectSpec

LogicMode = Literal["or", "not"]

_DEFAULT_ABSENT_COLORS: tuple[str, ...] = (
    "red",
    "blue",
    "green",
    "yellow",
    "white",
    "black",
    "orange",
    "purple",
    "pink",
    "brown",
    "gray",
)


@dataclass(frozen=True, slots=True)
class ColorLogicEpisode:
    """Resolved per-episode logic state for Pick Color (OR / NOT)."""

    logic_mode: LogicMode
    valid_targets: tuple[str, ...]
    excluded_targets: tuple[str, ...]
    category: str
    instruction_colors: tuple[str, ...]


def _clean_label(value: str) -> str:
    return value.strip().replace("_", " ")


def _spec_color(spec: ObjectSpec) -> str | None:
    attrs = getattr(spec, "attributes", None) or {}
    colors = attrs.get("color")
    if isinstance(colors, str):
        val = colors.strip().lower()
        return val or None
    if isinstance(colors, Sequence) and colors:
        val = str(colors[0]).strip().lower()
        return val or None
    return None


def resolve_pick_color_episode(
    *,
    logic_mode: LogicMode,
    specs: Sequence[ObjectSpec],
    seed: int,
    absent_color_pool: Sequence[str] = _DEFAULT_ABSENT_COLORS,
) -> ColorLogicEpisode:
    """Resolve valid targets and instruction colors for a Pick Color episode.

    For ``or``:
      - Samples 50/50 between dual-present (2 valid colors in scene + >=1
        invalid same-category distractor) and single-present (1 valid color
        in scene + 1 absent color not in scene + >=1 invalid distractor).
      - Randomly shuffles the two instruction colors.
      - Falls back to single-present if fewer than 3 distinct colors exist in
        the scene (still requires >=2 distinct colors so a distractor exists).
    For ``not``:
      - Picks 1 present color to exclude (guaranteed in scene) and marks all
        other same-category objects with a different color as valid targets.
    """
    if logic_mode not in ("or", "not"):
        raise ValueError(
            f"Unsupported logic_mode {logic_mode!r}; expected 'or' or 'not'."
        )
    if not specs:
        raise ValueError("Pick Color logic mode requires scene objects.")

    anchor_category = getattr(specs[0], "category", None)
    if not anchor_category:
        raise ValueError(
            "Pick Color logic mode requires objects with a non-empty category."
        )

    same_cat = [
        spec
        for spec in specs
        if getattr(spec, "category", None) == anchor_category
    ]
    by_color: dict[str, list[ObjectSpec]] = {}
    for spec in same_cat:
        color = _spec_color(spec)
        if color is not None:
            by_color.setdefault(color, []).append(spec)

    present_colors = sorted(by_color.keys())
    if len(present_colors) < 2:
        raise ValueError(
            f"Pick Color logic_mode={logic_mode!r} requires at least 2 "
            f"distinct colors of category {anchor_category!r} in scene, "
            f"got {present_colors}."
        )

    rng = random.Random(seed)

    if logic_mode == "not":
        excluded_color = rng.choice(present_colors)
        valid_targets = tuple(
            spec.scene_name
            for color in present_colors
            if color != excluded_color
            for spec in by_color[color]
        )
        excluded_targets = tuple(
            spec.scene_name for spec in by_color[excluded_color]
        )
        return ColorLogicEpisode(
            logic_mode="not",
            valid_targets=valid_targets,
            excluded_targets=excluded_targets,
            category=_clean_label(anchor_category),
            instruction_colors=(excluded_color,),
        )

    # logic_mode == "or"
    can_dual = len(present_colors) >= 3
    both_present = can_dual and (rng.random() < 0.5)

    if both_present:
        chosen_colors = rng.sample(present_colors, 2)
        valid_set = set(chosen_colors)
        valid_targets = tuple(
            spec.scene_name
            for color in present_colors
            if color in valid_set
            for spec in by_color[color]
        )
        excluded_targets = tuple(
            spec.scene_name
            for color in present_colors
            if color not in valid_set
            for spec in by_color[color]
        )
        instruction_colors = list(chosen_colors)
        rng.shuffle(instruction_colors)
        return ColorLogicEpisode(
            logic_mode="or",
            valid_targets=valid_targets,
            excluded_targets=excluded_targets,
            category=_clean_label(anchor_category),
            instruction_colors=tuple(instruction_colors),
        )

    # Single-present OR: 1 present color is valid, 1 absent color is only in
    # the instruction, remaining present color(s) are distractors.
    absent_candidates = [
        c.strip().lower()
        for c in absent_color_pool
        if c.strip().lower() not in by_color
    ]
    if not absent_candidates:
        raise ValueError(
            "No absent color available for single-present Pick Color OR."
        )
    valid_color = rng.choice(present_colors)
    absent_color = rng.choice(absent_candidates)
    valid_targets = tuple(spec.scene_name for spec in by_color[valid_color])
    excluded_targets = tuple(
        spec.scene_name
        for color in present_colors
        if color != valid_color
        for spec in by_color[color]
    )
    instruction_colors = [valid_color, absent_color]
    rng.shuffle(instruction_colors)
    return ColorLogicEpisode(
        logic_mode="or",
        valid_targets=valid_targets,
        excluded_targets=excluded_targets,
        category=_clean_label(anchor_category),
        instruction_colors=tuple(instruction_colors),
    )


_DEFAULT_ABSENT_CATEGORIES: tuple[str, ...] = (
    "apple",
    "banana",
    "pear",
    "orange",
    "peach",
    "mug",
    "cup",
    "bowl",
    "bottle",
    "sponge",
    "box",
    "can",
)

_SUPER_CATEGORY_SINGULAR: dict[str, str] = {
    "fruits": "fruit",
    "vegetables": "vegetable",
    "drinks": "drink",
    "snacks": "snack",
    "tableware": "tableware item",
    "kitchenware": "kitchenware item",
    "containers": "container",
    "toys": "toy",
    "tools": "tool",
    "electronic_accessories": "electronic accessory",
    "small_electronics": "small electronic device",
    "personal_care": "personal care item",
    "office_stationery": "office stationery item",
    "storage": "storage item",
    "ware": "drinkware item",
}


def _scope_display_name(super_category: str) -> str:
    key = super_category.strip().lower()
    if key in _SUPER_CATEGORY_SINGULAR:
        return _SUPER_CATEGORY_SINGULAR[key]
    clean = key.replace("_", " ")
    if clean.endswith("ies") and len(clean) > 3:
        return clean[:-3] + "y"
    if clean.endswith("s") and not clean.endswith("ss"):
        return clean[:-1]
    return clean


@dataclass(frozen=True, slots=True)
class CategoryLogicEpisode:
    """Resolved per-episode logic state for Pick Category (OR / NOT)."""

    logic_mode: LogicMode
    valid_targets: tuple[str, ...]
    excluded_targets: tuple[str, ...]
    instruction_categories: tuple[str, ...]
    scope_name: str | None = None


@dataclass(frozen=True, slots=True)
class SpatialDirectionsLogicEpisode:
    """Resolved per-episode logic state for Spatial Directions (OR / NOT)."""

    logic_mode: LogicMode
    valid_targets: tuple[str, ...]
    excluded_targets: tuple[str, ...]
    instruction_relations: tuple[str, ...]


def resolve_pick_category_episode(
    *,
    logic_mode: LogicMode,
    specs: Sequence[ObjectSpec],
    seed: int,
    absent_category_pool: Sequence[str] = _DEFAULT_ABSENT_CATEGORIES,
) -> CategoryLogicEpisode:
    """Resolve valid targets and instruction categories for Pick Category.

    - ``or``: does NOT restrict to the same super_category; 50/50 dual-present
      vs single-present (when >=3 distinct categories exist), always keeping
      >=1 invalid distractor in scene.
    - ``not``: restricts candidates to the anchor's ``super_category`` (e.g.,
      "fruit that is not banana"), guaranteeing the excluded category is in
      scene and objects outside that super_category are NOT valid.
    """
    if logic_mode not in ("or", "not"):
        raise ValueError(
            f"Unsupported logic_mode {logic_mode!r}; expected 'or' or 'not'."
        )
    if not specs:
        raise ValueError("Pick Category logic mode requires scene objects.")

    rng = random.Random(seed)

    if logic_mode == "not":
        anchor_super = getattr(specs[0], "super_category", None)
        if not anchor_super:
            raise ValueError(
                "Pick Category logic_mode='not' requires objects with a "
                "non-empty super_category."
            )
        in_scope = [
            spec
            for spec in specs
            if getattr(spec, "super_category", None) == anchor_super
        ]
        by_cat: dict[str, list[ObjectSpec]] = {}
        for spec in in_scope:
            cat = getattr(spec, "category", None)
            if cat:
                by_cat.setdefault(cat, []).append(spec)
        present_cats = sorted(by_cat.keys())
        if len(present_cats) < 2:
            raise ValueError(
                f"Pick Category logic_mode='not' requires at least 2 distinct "
                f"categories in super_category {anchor_super!r}, "
                f"got {present_cats}."
            )
        excluded_cat = rng.choice(present_cats)
        valid_targets = tuple(
            spec.scene_name
            for cat in present_cats
            if cat != excluded_cat
            for spec in by_cat[cat]
        )
        valid_set = set(valid_targets)
        excluded_targets = tuple(
            spec.scene_name
            for spec in specs
            if spec.scene_name not in valid_set
        )
        return CategoryLogicEpisode(
            logic_mode="not",
            valid_targets=valid_targets,
            excluded_targets=excluded_targets,
            instruction_categories=(_clean_label(excluded_cat),),
            scope_name=_scope_display_name(anchor_super),
        )

    # logic_mode == "or" (no super_category restriction)
    by_cat = {}
    for spec in specs:
        cat = getattr(spec, "category", None)
        if cat:
            by_cat.setdefault(cat, []).append(spec)
    present_cats = sorted(by_cat.keys())
    if len(present_cats) < 2:
        raise ValueError(
            f"Pick Category logic_mode='or' requires at least 2 distinct "
            f"categories in scene, got {present_cats}."
        )

    can_dual = len(present_cats) >= 3
    both_present = can_dual and (rng.random() < 0.5)

    if both_present:
        chosen = rng.sample(present_cats, 2)
        valid_set = set(chosen)
        valid_targets = tuple(
            spec.scene_name
            for cat in present_cats
            if cat in valid_set
            for spec in by_cat[cat]
        )
        excluded_targets = tuple(
            spec.scene_name
            for cat in present_cats
            if cat not in valid_set
            for spec in by_cat[cat]
        )
        instr_cats = list(chosen)
        rng.shuffle(instr_cats)
        return CategoryLogicEpisode(
            logic_mode="or",
            valid_targets=valid_targets,
            excluded_targets=excluded_targets,
            instruction_categories=tuple(_clean_label(c) for c in instr_cats),
        )

    absent_candidates = [
        c.strip().lower()
        for c in absent_category_pool
        if c.strip().lower() not in by_cat
    ]
    if not absent_candidates:
        raise ValueError(
            "No absent category available for single-present Pick Category OR."
        )
    valid_cat = rng.choice(present_cats)
    absent_cat = rng.choice(absent_candidates)
    valid_targets = tuple(spec.scene_name for spec in by_cat[valid_cat])
    excluded_targets = tuple(
        spec.scene_name
        for cat in present_cats
        if cat != valid_cat
        for spec in by_cat[cat]
    )
    instr_cats = [valid_cat, absent_cat]
    rng.shuffle(instr_cats)
    return CategoryLogicEpisode(
        logic_mode="or",
        valid_targets=valid_targets,
        excluded_targets=excluded_targets,
        instruction_categories=tuple(_clean_label(c) for c in instr_cats),
    )


def resolve_spatial_directions_episode(
    *,
    logic_mode: LogicMode,
    relation_by_scene_name: dict[str, str],
    seed: int,
    category_by_scene_name: dict[str, str] | None = None,
) -> SpatialDirectionsLogicEpisode:
    """Resolve valid targets and relations for Spatial Directions (OR / NOT).

    - ``or``: dual-present only; picks 2 of the directional candidates as
      valid (requires >=3 directional candidates so >=1 distractor remains).
    - ``not``: when ``category_by_scene_name`` contains mixed categories
      (e.g., 2 target-category objects + 2 different-category distractors),
      restricts the NOT scope to the target category (the category with >=2
      directional slots), excluding 1 of them and marking only the remaining
      same-category slot(s) valid while all other-category slots stay invalid.
    """
    if logic_mode not in ("or", "not"):
        raise ValueError(
            f"Unsupported logic_mode {logic_mode!r}; expected 'or' or 'not'."
        )
    items = sorted(relation_by_scene_name.items())
    if logic_mode == "or" and len(items) < 3:
        raise ValueError(
            f"Spatial Directions logic_mode='or' requires at least 3 "
            f"directional candidates, got {len(items)}."
        )
    if logic_mode == "not" and len(items) < 2:
        raise ValueError(
            f"Spatial Directions logic_mode='not' requires at least 2 "
            f"directional candidates, got {len(items)}."
        )

    rng = random.Random(seed)
    if logic_mode == "or":
        chosen = rng.sample(items, 2)
        rng.shuffle(chosen)
        valid_names = {name for name, _ in chosen}
        valid_targets = tuple(name for name, _ in items if name in valid_names)
        excluded_targets = tuple(
            name for name, _ in items if name not in valid_names
        )
        return SpatialDirectionsLogicEpisode(
            logic_mode="or",
            valid_targets=valid_targets,
            excluded_targets=excluded_targets,
            instruction_relations=tuple(rel for _, rel in chosen),
        )

    in_scope = items
    if category_by_scene_name:
        by_cat: dict[str, list[tuple[str, str]]] = {}
        for name, rel in items:
            cat = category_by_scene_name.get(name)
            if cat:
                by_cat.setdefault(cat, []).append((name, rel))
        multi_cats = [group for group in by_cat.values() if len(group) >= 2]
        if multi_cats:
            multi_cats.sort(key=lambda g: (-len(g), g[0][0]))
            in_scope = multi_cats[0]

    excluded_name, excluded_rel = rng.choice(in_scope)
    valid_names = {name for name, _ in in_scope if name != excluded_name}
    valid_targets = tuple(name for name, _ in items if name in valid_names)
    excluded_targets = tuple(
        name for name, _ in items if name not in valid_names
    )
    return SpatialDirectionsLogicEpisode(
        logic_mode="not",
        valid_targets=valid_targets,
        excluded_targets=excluded_targets,
        instruction_relations=(excluded_rel,),
    )


def rewrite_spatial_directions_asset_configs_for_not(
    asset_configs: dict,
    *,
    seed: int = 0,
) -> dict:
    """Keep 2 same-category slots and 2 distractor slots for spatial NOT."""
    from copy import deepcopy

    configs = deepcopy(asset_configs)
    pick_keys = sorted(k for k in configs if k.startswith("pick"))
    if len(pick_keys) < 4:
        return configs

    anchor_key = next(
        (k for k in pick_keys if "same_as" not in configs[k]),
        pick_keys[0],
    )
    anchor_filter = dict(configs[anchor_key].get("filter") or {})
    other_keys = [k for k in pick_keys if k != anchor_key]
    rng = random.Random(seed)
    keep_same = rng.choice(other_keys)
    distractor_keys = [k for k in other_keys if k != keep_same]

    for key in distractor_keys:
        orig = dict(configs[key])
        orig.pop("same_as", None)
        orig["anchor"] = anchor_key
        orig["differ"] = ["category"]
        orig["min_count"] = 1
        orig["max_count"] = 1
        orig["prim_name_prefix"] = key
        if anchor_filter and "filter" not in orig:
            orig["filter"] = dict(anchor_filter)
        configs[key] = orig
    return configs


LogicRole = Literal["pick", "place"]

_DEFAULT_ABSENT_CONTAINERS: tuple[str, ...] = (
    "bowl",
    "plate",
    "basket",
    "tray",
    "box",
    "pan",
    "pot",
)


@dataclass(frozen=True, slots=True)
class PlaceA2BLogicEpisode:
    """Resolved per-episode logic state for PlaceA2B (OR / NOT)."""

    logic_mode: LogicMode
    logic_role: LogicRole
    valid_picks: tuple[str, ...]
    valid_places: tuple[str, ...]
    instruction_categories: tuple[str, ...]
    scope_name: str | None = None


def resolve_place_a2b_episode(
    *,
    logic_mode: LogicMode,
    logic_role: LogicRole,
    pick_specs: Sequence[ObjectSpec],
    place_specs: Sequence[ObjectSpec],
    seed: int,
) -> PlaceA2BLogicEpisode:
    """Resolve valid pick/place sets for PlaceA2B OR / NOT.

    Only one role (``pick`` or ``place``) varies per episode:
      - ``logic_role='pick'``: reuses ``resolve_pick_category_episode`` on
        ``pick_specs`` while keeping ``place_specs[0]`` as the single place
        container.
      - ``logic_role='place'``: keeps ``pick_specs[0]`` as the single source
        object and resolves ``place_specs`` with 50/50 single/dual OR or
        container NOT (excluding 1 present container category).
    """
    if logic_mode not in ("or", "not"):
        raise ValueError(
            f"Unsupported logic_mode {logic_mode!r}; expected 'or' or 'not'."
        )
    if logic_role not in ("pick", "place"):
        raise ValueError(
            f"Unsupported logic_role {logic_role!r}; "
            "expected 'pick' or 'place'."
        )
    if not pick_specs or not place_specs:
        raise ValueError(
            "PlaceA2B logic mode requires both pick and place objects."
        )

    if logic_role == "pick":
        cat_ep = resolve_pick_category_episode(
            logic_mode=logic_mode,
            specs=pick_specs,
            seed=seed,
        )
        return PlaceA2BLogicEpisode(
            logic_mode=logic_mode,
            logic_role="pick",
            valid_picks=cat_ep.valid_targets,
            valid_places=(place_specs[0].scene_name,),
            instruction_categories=cat_ep.instruction_categories,
            scope_name=cat_ep.scope_name,
        )

    # logic_role == "place"
    by_cat: dict[str, list[ObjectSpec]] = {}
    for spec in place_specs:
        cat = getattr(spec, "category", None)
        if cat:
            by_cat.setdefault(cat, []).append(spec)
    present_cats = sorted(by_cat.keys())
    if len(present_cats) < 2:
        raise ValueError(
            f"PlaceA2B logic_role='place' logic_mode={logic_mode!r} requires "
            f"at least 2 distinct container categories, got {present_cats}."
        )

    rng = random.Random(seed)
    single_pick = (pick_specs[0].scene_name,)

    if logic_mode == "not":
        excluded_cat = rng.choice(present_cats)
        valid_places = tuple(
            spec.scene_name
            for cat in present_cats
            if cat != excluded_cat
            for spec in by_cat[cat]
        )
        return PlaceA2BLogicEpisode(
            logic_mode="not",
            logic_role="place",
            valid_picks=single_pick,
            valid_places=valid_places,
            instruction_categories=(_clean_label(excluded_cat),),
            scope_name="container",
        )

    # logic_mode == "or", logic_role == "place"
    can_dual = len(present_cats) >= 3
    both_present = can_dual and (rng.random() < 0.5)
    if both_present:
        chosen = rng.sample(present_cats, 2)
        valid_set = set(chosen)
        valid_places = tuple(
            spec.scene_name
            for cat in present_cats
            if cat in valid_set
            for spec in by_cat[cat]
        )
        instr_cats = list(chosen)
        rng.shuffle(instr_cats)
        return PlaceA2BLogicEpisode(
            logic_mode="or",
            logic_role="place",
            valid_picks=single_pick,
            valid_places=valid_places,
            instruction_categories=tuple(_clean_label(c) for c in instr_cats),
        )

    absent_candidates = [
        c.strip().lower()
        for c in _DEFAULT_ABSENT_CONTAINERS
        if c.strip().lower() not in by_cat
    ]
    if not absent_candidates:
        raise ValueError(
            "No absent container category available for "
            "single-present PlaceA2B OR."
        )
    valid_cat = rng.choice(present_cats)
    absent_cat = rng.choice(absent_candidates)
    valid_places = tuple(spec.scene_name for spec in by_cat[valid_cat])
    instr_cats = [valid_cat, absent_cat]
    rng.shuffle(instr_cats)
    return PlaceA2BLogicEpisode(
        logic_mode="or",
        logic_role="place",
        valid_picks=single_pick,
        valid_places=valid_places,
        instruction_categories=tuple(_clean_label(c) for c in instr_cats),
    )


class LogicStageSelector:
    """Check whether any entity currently bound to role completed a stage."""

    def __init__(self, *, tracker, context, role_id: str, stage: str) -> None:
        self.tracker = tracker
        self.context = context
        self.role_id = role_id
        self.stage = stage

    def __call__(self, env=None, env_idx: int = 0) -> bool:
        del env
        resolved = self.context.role_registry.resolve(
            self.role_id, env_idx=env_idx
        )
        targets = resolved if isinstance(resolved, list) else [resolved]
        allowed = {ref.scene_name for ref in targets}
        completed = self.tracker.completed_entities(
            self.stage, env_idx=env_idx
        )
        return any(entity in allowed for entity in completed)

    def reset(self) -> None:
        self.tracker.reset()


class LogicPlacePairSelector:
    """Check whether any valid (pick, place) pair completed placement."""

    def __init__(
        self,
        *,
        tracker,
        metric_store,
        context,
        pick_role: str = "pick",
        place_role: str = "place",
    ) -> None:
        self.tracker = tracker
        self.metric_store = metric_store
        self.context = context
        self.pick_role = pick_role
        self.place_role = place_role

    def __call__(self, env=None, env_idx: int = 0) -> bool:
        del env
        p_res = self.context.role_registry.resolve(
            self.pick_role, env_idx=env_idx
        )
        d_res = self.context.role_registry.resolve(
            self.place_role, env_idx=env_idx
        )
        allowed_picks = {
            ref.scene_name
            for ref in (p_res if isinstance(p_res, list) else [p_res])
        }
        allowed_places = {
            ref.scene_name
            for ref in (d_res if isinstance(d_res, list) else [d_res])
        }
        lifted = set(self.tracker.completed_entities("lift", env_idx=env_idx))
        current = self.metric_store.current
        if not current.global_values.get("gripper_open", False):
            return False
        within = current.binary.get("within_xy", {})
        for (src, dst), inside in within.items():
            if (
                inside
                and src in allowed_picks
                and src in lifted
                and dst in allowed_places
            ):
                return True
        return False

    def reset(self) -> None:
        self.tracker.reset()


def rewrite_asset_configs_for_logic_mode(
    asset_configs: dict,
    *,
    logic_mode: LogicMode | None,
    scope_type: Literal["color", "category", "place"],
    distractor_key: str = "distractors",
    anchor_role: str = "pick",
) -> dict:
    """Split distractor sampling in-memory while respecting YAML.

    For ``logic_mode == "not"`` (``color`` / ``category``):
      Respects the YAML's ``min_count`` / ``max_count`` total budget and merges
      custom ``match`` / ``differ`` / ``filter`` fields:
        - ``<distractor_key>_same_scope``: 1-2 in-scope candidates.
        - ``<distractor_key>_out_of_scope``: remaining distractor budget
          (omitted if YAML ``max_count <= 1``).
    For ``logic_mode == "or"`` with ``scope_type == "place"``:
      Ensures at least 2 distractor containers so dual-present OR can form
      2 valid containers + >=1 invalid container.
    """
    from copy import deepcopy

    if logic_mode is None or distractor_key not in asset_configs:
        return asset_configs

    configs = deepcopy(asset_configs)
    base_entry = configs[distractor_key]
    if not isinstance(base_entry, dict):
        return configs

    if logic_mode == "not" and scope_type in ("color", "category"):
        del configs[distractor_key]
        base_filter = dict(base_entry.get("filter") or {})
        base_prefix = str(base_entry.get("prim_name_prefix") or distractor_key)
        orig_min = max(1, int(base_entry.get("min_count", 1)))
        orig_max = max(orig_min, int(base_entry.get("max_count", orig_min)))
        orig_match = list(base_entry.get("match") or ())
        orig_differ = list(base_entry.get("differ") or ())

        scope_key = "category" if scope_type == "color" else "super_category"
        diff_key = "color" if scope_type == "color" else "category"

        same_match = list(dict.fromkeys([*orig_match, scope_key]))
        same_match = [k for k in same_match if k != diff_key]
        same_differ = list(dict.fromkeys([*orig_differ, diff_key]))
        same_differ = [k for k in same_differ if k != scope_key]

        same_min = 1
        same_max = min(2, max(1, orig_max - 1)) if orig_max >= 2 else 1

        same_scope = {
            **base_entry,
            "anchor": base_entry.get("anchor", anchor_role),
            "match": same_match,
            "differ": same_differ,
            "min_count": same_min,
            "max_count": same_max,
            "prim_name_prefix": f"{base_prefix}_scope",
        }
        configs[f"{distractor_key}_same_scope"] = same_scope

        out_max = orig_max - same_max
        if out_max >= 1:
            out_min = min(out_max, max(1, orig_min - same_max))
            out_match = [
                k for k in orig_match if k not in (scope_key, diff_key)
            ]
            out_differ = list(dict.fromkeys([*orig_differ, scope_key]))
            out_filter = dict(base_filter)
            out_filter.pop(scope_key, None)
            if scope_type == "category":
                if "domain" not in out_differ:
                    out_differ.append("domain")
                out_filter.pop("category", None)
                out_filter.pop("domain", None)
            out_of_scope = {
                **base_entry,
                "anchor": base_entry.get("anchor", anchor_role),
                "match": out_match,
                "differ": out_differ,
                "min_count": out_min,
                "max_count": out_max,
                "prim_name_prefix": f"{base_prefix}_out",
                "filter": out_filter,
            }
            configs[f"{distractor_key}_out_of_scope"] = out_of_scope
        return configs

    if logic_mode == "or" and scope_type == "place":
        entry = dict(base_entry)
        entry["min_count"] = max(2, int(entry.get("min_count", 1)))
        entry["max_count"] = max(
            entry["min_count"], int(entry.get("max_count", 2))
        )
        configs[distractor_key] = entry
        return configs

    return configs
