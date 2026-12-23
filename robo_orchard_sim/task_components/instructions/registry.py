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

"""Registry-backed instruction template helpers."""

from __future__ import annotations
from collections.abc import Mapping
from typing import Any

from typing_extensions import Literal

from robo_orchard_sim.task_components.instructions.base import (
    InstructionAttributeName,
    InstructionWrapper,
)

InstructionTemplate = Mapping[str, Any]

INSTRUCTION_TEMPLATE_REGISTRY: dict[str, InstructionTemplate] = {}


def register_instruction_template(
    name: str,
    template: InstructionTemplate,
) -> InstructionTemplate:
    """Register an in-memory instruction template by name."""
    registered = INSTRUCTION_TEMPLATE_REGISTRY.get(name)
    if registered == template:
        return template
    if registered is not None:
        raise ValueError(
            f"Duplicate instruction template registered: {name!r}."
        )
    INSTRUCTION_TEMPLATE_REGISTRY[name] = template
    return template


def get_instruction_template(template_name: str) -> InstructionTemplate:
    """Return the registered template payload for template_name."""
    try:
        return INSTRUCTION_TEMPLATE_REGISTRY[template_name]
    except KeyError as exc:
        known_templates = ", ".join(sorted(INSTRUCTION_TEMPLATE_REGISTRY))
        raise ValueError(
            "Unknown instruction template "
            f"{template_name!r}. Known templates: {known_templates}."
        ) from exc


def build_instruction_wrapper(
    template_name: str,
    template_mode: Literal["fixed", "variants"] = "fixed",
    actor_description_mode: Literal["raw", "seen", "unseen"] = "raw",
    attribute_name: InstructionAttributeName | None = None,
) -> InstructionWrapper:
    """Build an instruction wrapper from the registered template name."""
    get_instruction_template(template_name)
    return InstructionWrapper(
        template_name,
        template_mode=template_mode,
        actor_description_mode=actor_description_mode,
        attribute_name=attribute_name,
    )


register_instruction_template(
    "empty",
    {
        "counterfactual_condition": "empty",
        "fixed": "",
        "variants": [""],
    },
)

register_instruction_template(
    "generic_object",
    {
        "counterfactual_condition": "generic_object",
        "fixed": "Pick an object",
        "variants": [
            "Pick an object",
            "Pick up an object",
            "Lift an object",
        ],
    },
)

register_instruction_template(
    "absent_object",
    {
        "counterfactual_condition": "absent_object",
        "fixed": "Pick up {actor1.description}",
        "variants": [
            "Pick up {actor1.description}",
            "Grab {actor1.description}",
            "Lift {actor1.description}",
        ],
    },
)

register_instruction_template(
    "place_a2b_generic_object",
    {
        "counterfactual_condition": "generic_object",
        "fixed": "Pick up an object and place it into a container",
        "variants": [
            "Pick up an object and place it into a container",
        ],
    },
)


register_instruction_template(
    "place_a2b_default",
    {
        "actor_descriptions": {
            "pick": "{actor1.description}",
            "place": "{actor2.description}",
        },
        "fixed": (
            "Pick up {actor1.description} and place in {actor2.description}"
        ),
        "variants": [
            "Grab {actor1.description} and place it in {actor2.description}.",
            "Hold {actor1.description} and place it into {actor2.description}.",
            "Grab {actor1.description} and release it into {actor2.description}.",
            "Pick {actor1.description} and place in {actor2.description}.",
            "Grasp {actor1.description} and place it inside {actor2.description}.",
            "Grab {actor1.description} and set in {actor2.description}.",
            "Grasp {actor1.description} and set in {actor2.description}.",
            "Pick {actor1.description} and set it into {actor2.description}",
            "Lift {actor1.description} and drop it into {actor2.description}.",
            "Pick {actor1.description} and set it into {actor2.description}.",
            "Pick {actor1.description} up and set it in {actor2.description}.",
            "Take {actor1.description} and set it inside {actor2.description}.",
            "Lift {actor1.description} and drop it into {actor2.description}.",
            "Take {actor1.description} and place it into {actor2.description}.",
            "Hold {actor1.description} and place it in {actor2.description}.",
            "Hold {actor1.description} and place in {actor2.description}.",
            "Grasp {actor1.description} and set it into {actor2.description}.",
            "Pick {actor1.description} and release it into {actor2.description}.",
            "Lift {actor1.description} and put it into {actor2.description}.",
            "Grasp {actor1.description} and place it into {actor2.description}.",
            "Grab {actor1.description} and drop it inside {actor2.description}.",
            "Grasp {actor1.description} and drop it into {actor2.description}.",
            "Pick {actor1.description} and put it into {actor2.description}.",
            "Pick {actor1.description} and drop in {actor2.description}.",
            "Grab {actor1.description} and drop it in {actor2.description}.",
            "Take {actor1.description} and place it inside {actor2.description}.",
            "Pick up {actor1.description} and drop into {actor2.description}.",
            "Lift {actor1.description} and set it in {actor2.description}.",
            "Take {actor1.description} and drop it into {actor2.description}.",
            "Grab {actor1.description} and set it into {actor2.description}",
            "Grasp {actor1.description} and place into {actor2.description}.",
            "Lift {actor1.description} and release it into {actor2.description}",
            "Take {actor1.description} and release it into {actor2.description}.",
            "Grasp {actor1.description} and set it inside {actor2.description}.",
            "Take {actor1.description} and put it in {actor2.description}.",
            "Lift {actor1.description} and drop into {actor2.description}.",
            "Pick {actor1.description} and place into {actor2.description}.",
            "Take {actor1.description} and drop it into {actor2.description}.",
            "Pick {actor1.description} and drop it in {actor2.description}.",
            "Pick up {actor1.description} and put it in {actor2.description}.",
            "Lift {actor1.description} and set in {actor2.description}.",
            "Lift {actor1.description} and put it in {actor2.description}.",
            "Grasp {actor1.description} and put it in {actor2.description}.",
            "Grab {actor1.description} and release it into {actor2.description}.",
            "Take {actor1.description} and set it into {actor2.description}.",
            "Grab {actor1.description} and place it inside {actor2.description}.",
            "Hold {actor1.description} and release it into {actor2.description}.",
            "Lift {actor1.description} and place it into {actor2.description}.",
            "Hold {actor1.description} and place it into {actor2.description}.",
            "Hold {actor1.description} and place it in {actor2.description}.",
            "Lift {actor1.description} and place into {actor2.description}.",
            "Pick up {actor1.description} and put in {actor2.description}.",
            "Lift {actor1.description} and release it into {actor2.description}.",
            "Pick {actor1.description} up and place it in {actor2.description}.",
            "Grasp {actor1.description} and place it in {actor2.description}.",
            "Grasp {actor1.description} and place it inside {actor2.description}.",
            "Grab {actor1.description} and set it inside {actor2.description}.",
            "Grab {actor1.description} and drop into {actor2.description}.",
            "Take {actor1.description} and drop it in {actor2.description}.",
            "Pick {actor1.description} and drop into {actor2.description}.",
        ],
    },
)

register_instruction_template(
    "pick_default",
    {
        "actor_descriptions": {"pick": "{actor1.description}"},
        "fixed": "Pick up {actor1.description}",
        "variants": [
            "Pick up {actor1.description}.",
            "Grab {actor1.description}.",
            "Lift {actor1.description}.",
            "Pick {actor1.description} up.",
            "Grasp {actor1.description}.",
            "Take {actor1.description}.",
            "Lift the {actor1.description}.",
            "Pick up the {actor1.description}.",
        ],
    },
)

register_instruction_template(
    "articulated_operation",
    {
        "fixed": (
            "{operation_verb} the {joint_description} of the {description}."
        ),
    },
)

register_instruction_template(
    "stack_cubes_color_order",
    {
        "fixed": (
            "Stack the cubes bottom-to-top: "
            "{actor1[color]}, {actor2[color]}, "
            "{actor3[color]}, {actor4[color]}."
        ),
    },
)

register_instruction_template(
    "spatial_pick_default",
    {
        "actor_descriptions": {"pick": "{obj.category}"},
        "fixed": (
            "Pick up the {obj.category} {spatial_relation} "
            "the {ref_obj.category}."
        ),
        "variants": [
            (
                "Pick up the {obj.category} {spatial_relation} "
                "the {ref_obj.category}."
            ),
            (
                "Grab the {obj.category} {spatial_relation} "
                "the {ref_obj.category}."
            ),
            (
                "Lift the {obj.category} {spatial_relation} "
                "the {ref_obj.category}."
            ),
            (
                "Pick the {obj.category} {spatial_relation} "
                "the {ref_obj.category} up."
            ),
            (
                "Grasp the {obj.category} {spatial_relation} "
                "the {ref_obj.category}."
            ),
            (
                "Take the {obj.category} {spatial_relation} "
                "the {ref_obj.category}."
            ),
        ],
    },
)

register_instruction_template(
    "pick_attribute",
    {
        "actor_descriptions": {
            "pick": "{actor1.attribute_value} {actor1.category}"
        },
        "fixed": "Pick {actor1.attribute_value} {actor1.category}",
        "variants": [
            "Pick up {actor1.attribute_value} {actor1.category}.",
            "Grab {actor1.attribute_value} {actor1.category}.",
            "Lift {actor1.attribute_value} {actor1.category}.",
            "Pick {actor1.attribute_value} {actor1.category} up.",
            "Grasp {actor1.attribute_value} {actor1.category}.",
            "Take {actor1.attribute_value} {actor1.category}.",
            "Lift the {actor1.attribute_value} {actor1.category}.",
            "Pick up the {actor1.attribute_value} {actor1.category}.",
        ],
    },
)

register_instruction_template(
    "pick_attribute_or",
    {
        "actor_descriptions": {
            "pick": "{actor1.attribute_value} or {actor2.attribute_value} {actor1.category}"
        },
        "fixed": "Pick {actor1.attribute_value} or {actor2.attribute_value} {actor1.category}",
        "variants": [
            "Pick up a {actor1.attribute_value} or {actor2.attribute_value} {actor1.category}.",
            "Grab a {actor1.attribute_value} or {actor2.attribute_value} {actor1.category}.",
            "Lift a {actor1.attribute_value} or {actor2.attribute_value} {actor1.category}.",
            "Pick the {actor1.attribute_value} or {actor2.attribute_value} {actor1.category} up.",
            "Grasp a {actor1.attribute_value} or {actor2.attribute_value} {actor1.category}.",
            "Take a {actor1.attribute_value} or {actor2.attribute_value} {actor1.category}.",
        ],
    },
)

register_instruction_template(
    "pick_attribute_not",
    {
        "actor_descriptions": {
            "pick": "not {actor1.attribute_value} {actor1.category}"
        },
        "fixed": "Pick a {actor1.category} that is not {actor1.attribute_value}",
        "variants": [
            "Pick up a {actor1.category} that is not {actor1.attribute_value}.",
            "Grab a {actor1.category} that is not {actor1.attribute_value}.",
            "Lift a {actor1.category} that is not {actor1.attribute_value}.",
            "Pick a non-{actor1.attribute_value} {actor1.category} up.",
            "Grasp a {actor1.category} that is not {actor1.attribute_value}.",
            "Take a {actor1.category} that is not {actor1.attribute_value}.",
        ],
    },
)

register_instruction_template(
    "pick_category_or",
    {
        "actor_descriptions": {
            "pick": "{actor1.category} or {actor2.category}"
        },
        "fixed": "Pick {actor1.category} or {actor2.category}",
        "variants": [
            "Pick up a {actor1.category} or a {actor2.category}.",
            "Grab a {actor1.category} or a {actor2.category}.",
            "Lift a {actor1.category} or a {actor2.category}.",
            "Pick the {actor1.category} or the {actor2.category} up.",
            "Grasp a {actor1.category} or a {actor2.category}.",
            "Take a {actor1.category} or a {actor2.category}.",
        ],
    },
)

register_instruction_template(
    "pick_category_not",
    {
        "actor_descriptions": {
            "pick": "{scope_name} that is not {actor1.category}"
        },
        "fixed": "Pick a {scope_name} that is not {actor1.category}",
        "variants": [
            "Pick up a {scope_name} that is not a {actor1.category}.",
            "Grab a {scope_name} that is not a {actor1.category}.",
            "Lift a {scope_name} that is not a {actor1.category}.",
            "Pick any {scope_name} except the {actor1.category} up.",
            "Grasp a {scope_name} that is not a {actor1.category}.",
            "Take a {scope_name} that is not a {actor1.category}.",
        ],
    },
)

register_instruction_template(
    "spatial_pick_or",
    {
        "actor_descriptions": {
            "pick": "{obj.category} {spatial_relation_1} or {spatial_relation_2} the {ref_obj.category}"
        },
        "fixed": "Pick the {obj.category} {spatial_relation_1} or {spatial_relation_2} the {ref_obj.category}",
        "variants": [
            "Pick up the {obj.category} {spatial_relation_1} or {spatial_relation_2} the {ref_obj.category}.",
            "Grab the {obj.category} {spatial_relation_1} or {spatial_relation_2} the {ref_obj.category}.",
            "Lift the {obj.category} {spatial_relation_1} or {spatial_relation_2} the {ref_obj.category}.",
            "Grasp the {obj.category} {spatial_relation_1} or {spatial_relation_2} the {ref_obj.category}.",
            "Take the {obj.category} {spatial_relation_1} or {spatial_relation_2} the {ref_obj.category}.",
        ],
    },
)

register_instruction_template(
    "spatial_pick_not",
    {
        "actor_descriptions": {
            "pick": "{obj.category} that is not {spatial_relation} the {ref_obj.category}"
        },
        "fixed": "Pick the {obj.category} that is not {spatial_relation} the {ref_obj.category}",
        "variants": [
            "Pick up a {obj.category} that is not {spatial_relation} the {ref_obj.category}.",
            "Grab a {obj.category} that is not {spatial_relation} the {ref_obj.category}.",
            "Lift a {obj.category} that is not {spatial_relation} the {ref_obj.category}.",
            "Grasp a {obj.category} that is not {spatial_relation} the {ref_obj.category}.",
            "Take a {obj.category} that is not {spatial_relation} the {ref_obj.category}.",
        ],
    },
)

register_instruction_template(
    "place_a2b_pick_or",
    {
        "actor_descriptions": {
            "pick": "{actor1.category} or {actor1_alt.category}",
            "place": "{actor2.description}",
        },
        "fixed": "Place {actor1.category} or {actor1_alt.category} into {actor2.description}",
        "variants": [
            "Put a {actor1.category} or a {actor1_alt.category} into the {actor2.description}.",
            "Place a {actor1.category} or a {actor1_alt.category} inside the {actor2.description}.",
            "Move a {actor1.category} or a {actor1_alt.category} into the {actor2.description}.",
        ],
    },
)

register_instruction_template(
    "place_a2b_pick_not",
    {
        "actor_descriptions": {
            "pick": "{scope_name} that is not {actor1.category}",
            "place": "{actor2.description}",
        },
        "fixed": "Place a {scope_name} that is not {actor1.category} into {actor2.description}",
        "variants": [
            "Put a {scope_name} that is not a {actor1.category} into the {actor2.description}.",
            "Place a {scope_name} that is not a {actor1.category} inside the {actor2.description}.",
            "Move any {scope_name} except the {actor1.category} into the {actor2.description}.",
        ],
    },
)

register_instruction_template(
    "place_a2b_place_or",
    {
        "actor_descriptions": {
            "pick": "{actor1.description}",
            "place": "{actor2.category} or {actor2_alt.category}",
        },
        "fixed": "Place {actor1.description} into {actor2.category} or {actor2_alt.category}",
        "variants": [
            "Put the {actor1.description} into the {actor2.category} or the {actor2_alt.category}.",
            "Place the {actor1.description} inside the {actor2.category} or the {actor2_alt.category}.",
            "Move the {actor1.description} into the {actor2.category} or the {actor2_alt.category}.",
        ],
    },
)

register_instruction_template(
    "place_a2b_place_not",
    {
        "actor_descriptions": {
            "pick": "{actor1.description}",
            "place": "container that is not {actor2.category}",
        },
        "fixed": "Place {actor1.description} into a container that is not {actor2.category}",
        "variants": [
            "Put the {actor1.description} into a container that is not the {actor2.category}.",
            "Place the {actor1.description} inside a container other than the {actor2.category}.",
            "Move the {actor1.description} into any container except the {actor2.category}.",
        ],
    },
)
