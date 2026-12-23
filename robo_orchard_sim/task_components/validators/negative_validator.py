# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.

"""Consume rigid PnP operations independently of changing permissions."""

from __future__ import annotations
import math
from copy import deepcopy
from dataclasses import asdict, dataclass, replace

from robo_orchard_sim.task_components.role_registry import RoleRegistry
from robo_orchard_sim.task_components.validators.base import Validator
from robo_orchard_sim.task_components.validators.context import (
    ValidatorContext,
)
from robo_orchard_sim.task_components.validators.metrics import MetricStore
from robo_orchard_sim.task_components.validators.observation_frame import (
    ObservationFrame,
)
from robo_orchard_sim.task_components.validators.pnp_rubric import (
    PICK_ROLE,
    PLACE_ROLE,
    PnPCheckerSuite,
)
from robo_orchard_sim.task_components.validators.role_scope import RoleScope


@dataclass
class _PlacePrefix:
    """Unary history shared only until a pair starts its own attempt."""

    attempt: Validator
    pick_evidence: dict | None = None

    def seed(self, pair_attempt, store):
        """Fork milestones and stateful dwell, not the live metric store."""
        size = len(self.attempt.criteria)
        pair_attempt.criteria[:size] = deepcopy(
            self.attempt.criteria, {id(store): store}
        )
        pair_attempt.criteria_reached[:size] = self.attempt.criteria_reached


class OperationTracker:
    """Track rigid operations in one environment and continuous segment."""

    def __init__(self, roots, containers, rules, *, place_sources=None):
        self.roots = tuple(roots)
        self.containers = tuple(containers)
        self.rule_steps = {}
        for ordinal, rule in enumerate(rules, 1):
            if rule is not None:
                self.rule_steps.setdefault(rule, []).append(ordinal)
        self.rules = tuple(self.rule_steps)
        self.measurements = tuple(
            dict.fromkeys(rule.measurements for rule in self.rules)
        )
        scope = RoleScope.from_entities((*self.roots, *self.containers))
        self.stores = {rule: MetricStore(scope) for rule in self.rules}
        self.attempts = {(root, None): {} for root in self.roots}
        sources = self.roots if place_sources is None else place_sources
        self.place_prefixes = {
            root: {
                rule: _PlacePrefix(rule.attempt(store, root))
                for rule, store in self.stores.items()
            }
            for root in dict.fromkeys(sources)
            if len(self.containers) > 1
        }
        self.consumed = set()
        self.pick_evidence = {}

    def relation_targets(self, sources):
        """Observe active receivers plus any consumed pair awaiting exit."""
        if isinstance(sources, str):
            source_list = (sources,)
        else:
            source_list = tuple(sources)
        return {
            (source, target)
            for source in source_list
            for target in self.containers
            if source != target
        } | {pair for pair in self.consumed if pair[1] is not None}

    def _attempt(self, key, rule):
        attempts = self.attempts[key]
        if rule not in attempts:
            attempts[rule] = rule.attempt(self.stores[rule], *key)
        return attempts[rule]

    def _start_place_pairs(self, rule, sources):
        """An unseen pair has only unary history until its first active XY."""
        allowed_roots = set(sources)
        within = self.stores[rule].current.binary.get("within_xy", {})
        for key, inside in within.items():
            root = key[0]
            if (
                not inside
                or key in self.attempts
                or root not in allowed_roots
                or root not in self.place_prefixes
            ):
                continue
            self.attempts[key] = {}
            self.pick_evidence[key] = {}
            for config, prefix in self.place_prefixes[root].items():
                prefix.seed(self._attempt(key, config), self.stores[config])
                if prefix.pick_evidence is not None:
                    self.pick_evidence[key][config] = prefix.pick_evidence

    def _update_rule_stores(
        self,
        active_rule,
        sources,
        allowed_pairs,
        facts,
        draining,
    ):
        """Expose active-rule XY, including legal receivers during drain."""
        source_set = set(sources)
        pair_set = set(allowed_pairs)
        for rule, store in self.stores.items():
            current = facts[rule.measurements]
            if not pair_set:
                store.update(current)
                continue
            within = (
                {
                    pair: inside
                    for pair, inside in current.binary["within_xy"].items()
                    if pair[0] in source_set
                    and pair[1] != pair[0]
                    and (draining or pair not in pair_set)
                }
                if rule == active_rule
                else {}
            )
            store.update(replace(current, binary={"within_xy": within}))

    def _exited(self, key, rules, facts, evidence):
        source, target = key
        for rule in rules:
            current = facts[rule.measurements]
            if target is None:
                if current.unary["grasp_exited"][source]:
                    continue
                if not current.unary["lifted"][source]:
                    heights = evidence(source)
                    if all(
                        math.isfinite(heights[field])
                        for field in ("initial_height", "current_height")
                    ):
                        continue
                return False
            if (
                current.binary["within_xy"][key]
                and current.global_values["gripper_open"]
            ):
                return False
        return True

    def advance(
        self,
        *,
        rule,
        source,
        allowed,
        facts,
        positive_success,
        evidence,
        draining=False,
        allowed_sources=None,
        allowed_place_pairs=None,
    ):
        """Return only newly completed, unauthorized operations this frame."""
        valid_sources = (
            (source,)
            if allowed_sources is None
            else tuple(dict.fromkeys(allowed_sources))
        )
        valid_place_pairs = (
            tuple(allowed_place_pairs)
            if allowed_place_pairs is not None
            else ((source, allowed),)
            if allowed is not None
            else ()
        )
        self._update_rule_stores(
            rule, valid_sources, valid_place_pairs, facts, draining
        )
        self._start_place_pairs(rule, valid_sources)
        for root, prefixes in self.place_prefixes.items():
            for prefix in prefixes.values():
                if prefix.attempt.score(None).success and (
                    prefix.pick_evidence is None
                ):
                    prefix.pick_evidence = evidence(root)
        for key in tuple(self.consumed):
            if self._exited(key, self.rules, facts, evidence):
                self.consumed.remove(key)
                if key in self.attempts:
                    self.attempts[key].clear()
                self.pick_evidence.pop(key, None)
        if positive_success:
            if valid_place_pairs:
                for pair in valid_place_pairs:
                    if pair[0] in self.place_prefixes:
                        self.attempts.setdefault(pair, {})
                    self.consumed.add(pair)
            else:
                for valid_root in valid_sources:
                    self.consumed.add((valid_root, None))

        valid_source_set = set(valid_sources)
        valid_pair_set = set(valid_place_pairs)
        events = []
        for key in self.attempts:
            if key in self.consumed:
                continue
            root, receiver = key
            hits = []
            for current_rule in self.rules:
                attempt = self._attempt(key, current_rule)
                output = attempt.score(None)
                current = facts[current_rule.measurements]
                if (
                    receiver is not None
                    and output.metrics["criteria_met_now"]["lift_pick"]
                ):
                    saved = self.pick_evidence.setdefault(key, {})
                    if current_rule not in saved:
                        saved[current_rule] = evidence(root)
                if output.success:
                    hits.append((current_rule, output, current))
            if not hits:
                continue
            self.consumed.add(key)
            if (
                draining
                or (receiver is None and root in valid_source_set)
                or (receiver is not None and key in valid_pair_set)
            ):
                continue
            allowed_for_root = next(
                (dst for src, dst in valid_place_pairs if src == root),
                allowed,
            )
            event = {
                "reason": "wrong_object_lifted"
                if receiver is None
                else "wrong_place_target",
                "source": root,
                "actual": receiver or root,
                "allowed": source if receiver is None else allowed_for_root,
                "rules": [],
                **evidence(root),
            }
            for hit, output, current in hits:
                detail = {
                    "rubric": "pick_rigid"
                    if allowed is None
                    else "place_a2b_rigid",
                    "step_ordinals": list(self.rule_steps[hit]),
                    **asdict(hit),
                    "success_criteria": list(
                        output.metrics["criteria_reached"]
                    ),
                    "criteria_reached": output.metrics["criteria_reached"],
                    "criteria_met_now": output.metrics["criteria_met_now"],
                    **{
                        metric: current.unary[metric][root]
                        for metric in ("contacted", "grasped", "lifted")
                    },
                }
                if receiver is not None:
                    detail.update(
                        within_xy=current.binary["within_xy"][key],
                        gripper_open=current.global_values["gripper_open"],
                        pick_evidence=self.pick_evidence[key][hit],
                    )
                event["rules"].append(detail)
            events.append(event)
        return sorted(
            events,
            key=lambda item: (item["source"], item["actual"], item["reason"]),
        )


class NegativeValidator:
    """Observe one episode; the evaluator arbitrates terminal events."""

    def __init__(self, scope, steps):
        self.scope = scope
        self.steps = tuple(steps)
        self.step_rules = tuple(
            (
                None
                if permission is None
                else task.rigid_pnp_rubric()
                if permission.place_pairs
                else task.rigid_pick_rubric()
            )
            for (task, _), permission in zip(
                steps, scope.permissions, strict=True
            )
        )
        self.rules = tuple(
            dict.fromkeys(rule for rule in self.step_rules if rule is not None)
        )
        if not self.rules:
            raise ValueError("No rigid manipulation rules to monitor")
        role_members = {PICK_ROLE: scope.lift_roots}
        if scope.containers:
            role_members[PLACE_ROLE] = scope.containers
        self.negative_scope = RoleScope.from_role_members(role_members)
        self.reset()

    def reset(self):
        """Discard baselines, consumed operations, frames and failures."""
        self.domain = None
        self.reader = None
        self.baseline = None
        self.active = None
        self.trackers = {}
        self.completed = set()
        self.last = {}
        self.failures = {}

    def prepare(self, env, context):
        """Validate the selected rigid leaves and their physical mappings."""
        if context is None or context.robot is None:
            raise ValueError(
                "Rigid PnP negative validation requires robot context"
            )
        domain = list(self.negative_scope.entities)
        for (task, bindings), rule in zip(
            self.steps, self.step_rules, strict=True
        ):
            if rule is None:
                continue
            registry = RoleRegistry(num_envs=env.num_envs)
            for env_idx in range(env.num_envs):
                for role, target in bindings.items():
                    if isinstance(target, (list, tuple)):
                        registry.bind_many(env_idx, role, list(target))
                    else:
                        registry.bind_one(env_idx, role, target)
            validator = task.build_validator(
                context=ValidatorContext(context.robot, registry)
            )
            if validator.fixed_horizon:
                raise ValueError(
                    "Rigid PnP negative validation is incompatible with "
                    "fixed_horizon/counterfactual validators"
                )
            domain.extend(validator.metric_store.scope.entities)
        self.domain = RoleScope.from_entities(domain)
        self.reader = self.rules[0].measurements.contact_checker()
        self.reader.prepare(env, context, self.domain)

    def activate(self, index, env, validator):
        """Switch permissions without replaying or scoring a boundary frame."""
        self.active = index
        self.completed.clear()
        if self.step_rules[index] is None:
            self.baseline = None
            self.reader = None
            self.trackers.clear()
            return
        if validator.fixed_horizon:
            raise ValueError(
                "Rigid PnP negative validation is incompatible with "
                "fixed_horizon validators"
            )
        if self.domain is None:
            self.prepare(env, validator.context)
        if self.baseline is None:
            context = validator.context
            self.baseline = ValidatorContext(
                context.robot, context.role_registry
            )
            self.baseline.capture_init_states(env, list(self.scope.lift_roots))
            if self.reader is None:
                self.reader = self.rules[0].measurements.contact_checker()
                self.reader.prepare(env, context, self.domain)

    def evaluate(self, env, validator, *, action_step, env_idx=0):
        """Observe one action and advance independent rubric histories."""
        if env_idx in self.failures:
            return self.finalize(env_idx), []
        if env_idx in self.last:
            previous, output = self.last[env_idx]
            if action_step == previous:
                return output, []
            if action_step < previous:
                raise ValueError(
                    "Negative validation action steps must increase"
                )
        if self.active is None or self.baseline is None:
            raise RuntimeError("No active rigid PnP segment")
        rule = self.step_rules[self.active]
        permissions = self.scope.permissions[self.active]
        source = permissions.lift_roots[0]
        has_placement = bool(permissions.place_pairs)
        allowed = permissions.place_pairs[0][1] if has_placement else None
        if env_idx not in self.trackers:
            self.trackers[env_idx] = OperationTracker(
                self.scope.lift_roots,
                self.scope.containers,
                self.step_rules,
                place_sources=(
                    pair[0]
                    for permission in self.scope.permissions
                    if permission is not None
                    for pair in permission.place_pairs
                ),
            )
        tracker = self.trackers[env_idx]
        draining = env_idx in self.completed
        positive_scope = validator.metric_store.scope
        suite = validator.checker_suite
        placement = (
            suite.custom_placement
            if isinstance(suite, PnPCheckerSuite)
            else None
        )
        positive_pairs = (
            positive_scope.relation_pairs(PICK_ROLE, PLACE_ROLE)
            if has_placement and not draining and placement is None
            else ()
        )
        pairs = (
            tracker.relation_targets(permissions.lift_roots)
            if has_placement
            else set()
        )
        frame = ObservationFrame(
            env,
            env_idx,
            self.baseline,
            self.domain,
            self.reader,
            self.rules[0].measurements,
            pairs.union(positive_pairs),
        )
        if draining:
            positive = self.last[env_idx][1]
        else:
            validator.metric_store.update(
                frame.metrics(
                    rule.measurements,
                    validator.context,
                    positive_scope,
                    positive_pairs,
                    positive=True,
                    placement=placement,
                    include_placement=has_placement,
                )
            )
            positive = validator.score(env, env_idx)
        facts = {
            params: frame.metrics(
                params,
                self.baseline,
                self.negative_scope,
                pairs,
                include_placement=has_placement,
            )
            for params in tracker.measurements
        }
        events = tracker.advance(
            rule=rule,
            source=source,
            allowed=allowed,
            facts=facts,
            positive_success=positive.success and not draining,
            evidence=frame.evidence,
            draining=draining,
            allowed_sources=permissions.lift_roots,
            allowed_place_pairs=permissions.place_pairs,
        )
        for event in events:
            event.update(
                lift_roots=list(permissions.lift_roots),
                place_pairs=list(permissions.place_pairs),
                lift_candidates=list(self.scope.lift_roots),
                container_candidates=list(self.scope.containers),
            )
        if positive.success:
            self.completed.add(env_idx)
        self.last[env_idx] = action_step, positive
        return positive, events

    def confirm_failure(self, output, reason, env_idx=0):
        """Latch the first adjudicated failure."""
        if env_idx not in self.failures:
            self.failures[env_idx] = deepcopy(
                replace(
                    output, success=False, failed=True, failure_reason=reason
                )
            )
        return self.finalize(env_idx)

    def finalize(self, env_idx=0):
        """Read a terminal snapshot without advancing any selector."""
        if env_idx in self.failures:
            return deepcopy(self.failures[env_idx])
        return deepcopy(self.last[env_idx][1])
