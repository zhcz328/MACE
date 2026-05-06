from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from mace.schema import CaseContext
from mace.retriever import RetrievedRule


LEFT_TERMS = {"left", "lt", "l"}
RIGHT_TERMS = {"right", "rt", "r"}
PRIOR_TERMS = {"prior", "previous", "compared with", "comparison"}


@dataclass
class ValidationResult:
    flags: List[str]
    violated_rule_ids: List[str]


def _contains_any(text: str, terms: set[str]) -> bool:
    t = text.lower()
    return any(x in t for x in terms)


def _rule_forbidden_hit(text: str, dont_text: str) -> bool:
    """Approximate semantic check for 'dont' rules by keyword overlap."""
    d = dont_text.strip().lower()
    if not d:
        return False
    if d in text:
        return True
    clause = re.sub(r"^\s*do not\s+", "", d)
    if clause and clause in text:
        return True
    tokens = [
        t
        for t in re.findall(r"[a-z_]+", clause or d)
        if len(t) >= 5 and t not in {"should", "would", "could", "state", "claim", "exists"}
    ]
    if not tokens:
        return False
    if "normal" in tokens:
        return ("normal" in text) and any(tok in text for tok in tokens if tok != "normal")
    head = tokens[:2]
    return len(head) == 2 and all(tok in text for tok in head)


class RuleValidator:
    def validate(self, report: str, context: CaseContext, retrieved: List[RetrievedRule]) -> ValidationResult:
        text = report.lower()
        flags: List[str] = []
        violated_rule_ids: List[str] = []

        # generic hard checks
        if not context.has_prior and _contains_any(text, PRIOR_TERMS):
            flags.append("forbidden_prior_comparison")

        if "left" in text and "right" in text:
            # Simple contradiction heuristic for one finding token across both sides.
            if re.search(r"left .* pneumothorax.* right .* pneumothorax", text):
                flags.append("possible_laterality_conflict_pneumothorax")

        # rule-level lightweight check
        for row in retrieved:
            rule = row.rule
            bad = False
            for dont in rule.instruction.dont:
                if _rule_forbidden_hit(text, dont):
                    bad = True
            if rule.subtype == "laterality":
                if "left/right" in " ".join(rule.error_patterns).lower():
                    if "left" in text and "right" in text and "swapped" in text:
                        bad = True
            if bad:
                violated_rule_ids.append(rule.rule_id)
                flags.append(f"rule_violation:{rule.rule_id}")

        return ValidationResult(flags=flags, violated_rule_ids=violated_rule_ids)

