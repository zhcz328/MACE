from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from mace.schema import CaseContext, Rule


def _get_field(context: CaseContext, field: str) -> Any:
    if field.startswith("context."):
        field = field[len("context.") :]
    if hasattr(context, field):
        return getattr(context, field)
    return context.extra.get(field)


def _match_condition(context: CaseContext, cond: Dict[str, Any]) -> bool:
    left = _get_field(context, cond.get("field", ""))
    op = cond.get("op", "eq")
    right = cond.get("value")

    if op == "contains":
        if left is None:
            return False
        return right in left
    if op == "not_contains":
        if left is None:
            return True
        return right not in left
    if op == "eq":
        return left == right
    if op == "neq":
        return left != right
    if op == "in":
        return left in right
    if op == "not_in":
        return left not in right
    return False


def _match_conditions(context: CaseContext, conditions: Dict[str, Any]) -> Tuple[bool, float]:
    all_rules = conditions.get("all", [])
    any_rules = conditions.get("any", [])
    all_ok = all(_match_condition(context, c) for c in all_rules) if all_rules else True
    any_ok = any(_match_condition(context, c) for c in any_rules) if any_rules else True

    if not (all_ok and any_ok):
        return False, 0.0

    total = len(all_rules) + len(any_rules)
    if total == 0:
        return True, 1.0
    matched = sum(1 for c in all_rules if _match_condition(context, c))
    if any_rules:
        matched += max(1, sum(1 for c in any_rules if _match_condition(context, c)))
    return True, matched / total


def _scope_score(context: CaseContext, rule: Rule) -> float:
    scope = rule.scope or {}
    score = 0.0
    denom = 0.0

    anatomy = scope.get("anatomy", [])
    if anatomy:
        denom += 1.0
        hit = len(set(anatomy).intersection(set(context.visible_regions)))
        score += hit / max(1, len(anatomy))

    views = scope.get("view_position", [])
    if views:
        denom += 1.0
        score += 1.0 if context.view_position in views else 0.0

    if denom == 0:
        return 1.0
    return score / denom


@dataclass
class RetrievedRule:
    rule: Rule
    final_score: float
    condition_score: float
    scope_score: float
    historical_success: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule.rule_id,
            "rule_type": self.rule.rule_type,
            "title": self.rule.title,
            "final_score": self.final_score,
            "condition_score": self.condition_score,
            "scope_score": self.scope_score,
            "historical_success": self.historical_success,
        }


class HybridRetriever:
    """Hybrid retrieval with hard condition filter + weighted rank."""

    def __init__(self, top_k: int = 12):
        self.top_k = top_k

    def retrieve(self, context: CaseContext, rules: List[Rule]) -> List[RetrievedRule]:
        candidates: List[RetrievedRule] = []
        for rule in rules:
            if rule.status != "active":
                continue
            ok, condition_score = _match_conditions(context, rule.conditions or {})
            if not ok:
                continue
            scope_score = _scope_score(context, rule)
            success_rate = (
                (rule.evidence.success / max(1, rule.evidence.support))
                if rule.evidence.support > 0
                else 0.5
            )
            final = (
                0.45 * condition_score
                + 0.25 * float(rule.priority)
                + 0.20 * success_rate
                + 0.10 * scope_score
            )
            candidates.append(
                RetrievedRule(
                    rule=rule,
                    final_score=final,
                    condition_score=condition_score,
                    scope_score=scope_score,
                    historical_success=success_rate,
                )
            )

        candidates.sort(key=lambda x: x.final_score, reverse=True)
        if not candidates:
            return []

        # category quota: anatomy 50%, correction 30%, constraint 20%
        quota = {
            "anatomy_description_rule": max(1, int(self.top_k * 0.5)),
            "error_correction_rule": max(1, int(self.top_k * 0.3)),
            "consistency_constraint": max(1, int(self.top_k * 0.2)),
        }

        selected: List[RetrievedRule] = []
        consumed = {k: 0 for k in quota}
        for row in candidates:
            typ = row.rule.rule_type
            if consumed.get(typ, 0) < quota.get(typ, 0):
                selected.append(row)
                consumed[typ] += 1
            if len(selected) >= self.top_k:
                break

        if len(selected) < self.top_k:
            used = {r.rule.rule_id for r in selected}
            for row in candidates:
                if row.rule.rule_id in used:
                    continue
                selected.append(row)
                if len(selected) >= self.top_k:
                    break

        return selected


