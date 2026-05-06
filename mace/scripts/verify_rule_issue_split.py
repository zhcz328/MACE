from __future__ import annotations

from typing import Any, Dict, List

from mace.config import CuratorConfig, ReflectorConfig
from mace.curator import Curator
from mace.codex_updater import CodexUpdater
from mace.reflector import Reflector
from mace.schema import CaseContext, CaseSample, Rule


def _mk_rule(rule_id: str, subtype: str, title: str, priority: float = 0.7) -> Rule:
    return Rule.from_dict(
        {
            "rule_id": rule_id,
            "rule_type": "error_correction_rule",
            "subtype": subtype,
            "title": title,
            "priority": priority,
            "status": "active",
            "instruction": {
                "do": [f"Follow {subtype} guidance."],
                "dont": ["Do not violate the rule."],
                "template_hint": title,
            },
            "error_patterns": [subtype],
            "evidence": {"support": 3, "success": 1, "failure": 1},
            "score": {"confidence": 0.7, "impact_delta_f1": 0.0, "hallucination_reduction": 0.0},
            "lifecycle": {"owner": "verify_rule_issue_split"},
        }
    )


def _print_check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    suffix = f" | {detail}" if detail else ""
    print(f"[{status}] {name}{suffix}")


def _ensure(ok: bool, msg: str) -> None:
    if not ok:
        raise AssertionError(msg)


def _validate_missing_rule(reflector: Reflector) -> Dict[str, Any]:
    ctx = CaseContext(
        case_id="CASE_MISSING",
        finding_candidates=["left pleural effusion"],
        visible_regions=["left_cpa"],
        view_position="PA",
    )
    sample = CaseSample(
        case_id="CASE_MISSING",
        image_path="",
        ref_report="Findings: Left pleural effusion. Impression: Small left pleural effusion.",
        context=ctx,
    )
    out = reflector.reflect_from_playbook(
        sample=sample,
        pred_report="Findings: Mild bibasal opacity. Impression: No pleural effusion.",
        selected_rules=[],
        used_rule_ids=[],
        rule_bank_rules=[],
    )
    summary = out.get("rule_issue_type_summary", {}) if isinstance(out.get("rule_issue_type_summary", {}), dict) else {}
    missing_cnt = int(summary.get("missing_rule", 0) or 0)
    exist_cnt = int(summary.get("existing_rule_not_followed", 0) or 0)
    ok = (missing_cnt > 0) and (exist_cnt == 0)
    _print_check(
        "Reflector missing_rule split",
        ok,
        f"missing_rule={missing_cnt}, existing_rule_not_followed={exist_cnt}",
    )
    _ensure(ok, "Reflector did not classify missing-rule case correctly.")
    return out


def _validate_existing_not_followed(reflector: Reflector, rules: List[Rule]) -> Dict[str, Any]:
    ctx = CaseContext(
        case_id="CASE_EXISTING",
        finding_candidates=["left pleural effusion"],
        visible_regions=["left_cpa"],
        view_position="PA",
    )
    sample = CaseSample(
        case_id="CASE_EXISTING",
        image_path="",
        ref_report="Findings: Left pleural effusion. Impression: Small left pleural effusion.",
        context=ctx,
    )
    out = reflector.reflect_from_playbook(
        sample=sample,
        pred_report="Findings: Right pleural effusion. Impression: Right pleural effusion.",
        selected_rules=rules,
        used_rule_ids=[r.rule_id for r in rules],
        rule_bank_rules=rules,
    )
    has_existing = bool(out.get("has_relevant_existing_rule", False))
    rows = out.get("existing_rule_not_followed_records", [])
    has_rows = isinstance(rows, list) and len(rows) > 0
    has_match_ids = any(
        isinstance(r, dict) and isinstance(r.get("matched_rule_ids", []), list) and len(r.get("matched_rule_ids", [])) > 0
        for r in (rows if isinstance(rows, list) else [])
    )
    ok = has_existing and has_rows and has_match_ids
    _print_check(
        "Reflector existing_rule_not_followed split",
        ok,
        f"has_existing={has_existing}, records={len(rows) if isinstance(rows, list) else 0}",
    )
    _ensure(ok, "Reflector did not classify existing-rule-not-followed case correctly.")
    return out


def _validate_rulebank_only_coverage(reflector: Reflector, rules: List[Rule]) -> Dict[str, Any]:
    ctx = CaseContext(
        case_id="CASE_RULEBANK_ONLY",
        finding_candidates=["left pleural effusion"],
        visible_regions=["left_cpa"],
        view_position="PA",
    )
    sample = CaseSample(
        case_id="CASE_RULEBANK_ONLY",
        image_path="",
        ref_report="Findings: Left pleural effusion. Impression: Small left pleural effusion.",
        context=ctx,
    )
    out = reflector.reflect_from_playbook(
        sample=sample,
        pred_report="Findings: Right pleural effusion. Impression: Right pleural effusion.",
        selected_rules=[],
        used_rule_ids=[],
        rule_bank_rules=rules,
    )
    rows = out.get("rule_issue_records", []) if isinstance(out.get("rule_issue_records", []), list) else []
    rec = next((x for x in rows if isinstance(x, dict)), {})
    has_existing = bool(out.get("has_relevant_existing_rule", False))
    issue_type = str(rec.get("rule_issue_type", "")).strip()
    source = str(rec.get("matched_rule_source", "")).strip().lower()
    bank_only = bool(rec.get("rule_bank_covered_but_not_in_playbook", False))
    ok = (not has_existing) and issue_type == "missing_rule" and source == "rule_bank" and bank_only
    _print_check(
        "Reflector rulebank-only split",
        ok,
        f"has_existing={has_existing}, issue_type={issue_type}, source={source}, bank_only={bank_only}",
    )
    _ensure(ok, "Reflector misclassified rulebank-only coverage as existing_rule_not_followed.")
    return out


def _validate_curator_and_updater(
    curator: Curator,
    updater: CodexUpdater,
    reflections: List[Dict[str, Any]],
    rules: List[Rule],
) -> None:
    cur_out = curator.curate_from_reflections(reflections=reflections, rule_bank_rules=rules)
    rev = cur_out.get("existing_rule_revision_candidates", [])
    rev_ok = isinstance(rev, list) and len(rev) > 0
    _print_check(
        "Curator existing_rule_revision_candidates",
        rev_ok,
        f"count={len(rev) if isinstance(rev, list) else 0}",
    )
    _ensure(rev_ok, "Curator did not output existing_rule_revision_candidates.")

    # 寮哄寲璺緞楠岃瘉锛氱粰鍒拌冻澶?support锛屽繀椤诲簲鐢ㄥ埌宸叉湁瑙勫垯銆?    boosted_candidates: List[Dict[str, Any]] = []
    for row in rev:
        if not isinstance(row, dict):
            continue
        x = dict(row)
        x["support_count"] = max(3, int(x.get("support_count", 0) or 0))
        if not isinstance(x.get("suggested_actions", []), list) or not x.get("suggested_actions"):
            x["suggested_actions"] = ["raise_rule_priority"]
        boosted_candidates.append(x)

    cur_for_updater = dict(cur_out)
    cur_for_updater["existing_rule_revision_candidates"] = boosted_candidates

    # 缁?mapped_to_existing 鍏滃簳锛岄伩鍏嶅洜鏍锋湰杩囧皬瑙﹀彂绌?strengthen銆?    mapped = []
    for r in rules:
        mapped.append({"rule_id": r.rule_id, "match_count": 3, "violation_count": 3})
    cur_for_updater["mapped_to_existing"] = mapped

    plan = updater.generate_updated_playbook(
        current_codex=[r.to_dict() for r in rules],
        rule_bank=[r.to_dict() for r in rules],
        curator_output=cur_for_updater,
        allow_shadow_promotion=False,
        validation_samples=[],
        generator=None,
        evaluator=None,
    )
    rev_sum = plan.get("existing_rule_revision_summary", {})
    applied = plan.get("applied_existing_rule_revisions", [])
    applied_ok = isinstance(rev_sum, dict) and int(rev_sum.get("num_applied", 0) or 0) > 0 and isinstance(applied, list) and len(applied) > 0
    _print_check(
        "Updater existing-rule strengthening path",
        applied_ok,
        f"summary={rev_sum}",
    )
    _ensure(applied_ok, "Updater did not apply existing-rule revisions.")

    draft = plan.get("updated_codex_draft", [])
    draft_rows = [x for x in draft if isinstance(x, dict)]
    mark_ok = any(
        bool(x.get("needs_strengthening", False)) or int(x.get("noncompliance_count", 0) or 0) > 0
        for x in draft_rows
    )
    _print_check(
        "Updater wrote strengthening marks",
        mark_ok,
    )
    _ensure(mark_ok, "Updater did not write strengthening marks into updated_codex_draft.")


def _validate_compatibility() -> None:
    legacy_rule = {
        "rule_id": "LEGACY_RULE_1",
        "rule_type": "error_correction_rule",
        "subtype": "legacy_subtype",
        "title": "Legacy rule",
        "priority": 0.5,
        "status": "active",
        "version": 1,
        "scope": {},
        "conditions": {},
        "instruction": {"do": ["a"], "dont": ["b"]},
        "error_patterns": [],
        "evidence": {"support": 0, "success": 0, "failure": 0},
        "score": {},
        "lifecycle": {},
    }
    _ = Rule.from_dict(legacy_rule)
    _print_check("Legacy rule compatibility", True)


def _validate_rulebank_only_not_strengthened(
    curator: Curator,
    updater: CodexUpdater,
    refl_rulebank_only: Dict[str, Any],
    rules: List[Rule],
) -> None:
    cur_out = curator.curate_from_reflections(reflections=[refl_rulebank_only], rule_bank_rules=rules)
    rev = cur_out.get("existing_rule_revision_candidates", [])
    rev_empty = isinstance(rev, list) and len(rev) == 0
    _print_check(
        "Curator skips rulebank-only existing revisions",
        rev_empty,
        f"count={len(rev) if isinstance(rev, list) else 0}",
    )
    _ensure(rev_empty, "Curator should not emit existing_rule_revision_candidates for rulebank-only matches.")

    plan = updater.generate_updated_playbook(
        current_codex=[],
        rule_bank=[r.to_dict() for r in rules],
        curator_output=cur_out,
        allow_shadow_promotion=False,
        validation_samples=[],
        generator=None,
        evaluator=None,
    )
    rev_sum = plan.get("existing_rule_revision_summary", {})
    applied = int(rev_sum.get("num_applied", 0) or 0) if isinstance(rev_sum, dict) else 0
    ok = applied == 0
    _print_check(
        "Updater skips rulebank-only strengthening",
        ok,
        f"summary={rev_sum}",
    )
    _ensure(ok, "Updater should not strengthen rulebank-only (non-playbook) rules.")


def main() -> None:
    reflector = Reflector(ReflectorConfig(mode="rule"))
    curator = Curator(CuratorConfig(mode="rule"))
    updater = CodexUpdater()

    rule_lat = _mk_rule("R_LAT_1", "laterality_consistency", "Avoid laterality inconsistency in pleural findings", 0.6)
    rule_pl = _mk_rule("R_PL_1", "pleural_effusion_reporting", "Report supported pleural findings conservatively", 0.65)
    rules = [rule_pl, rule_lat]

    refl_missing = _validate_missing_rule(reflector)
    refl_rulebank_only = _validate_rulebank_only_coverage(reflector, rules)
    refl_existing = _validate_existing_not_followed(reflector, rules)
    _validate_curator_and_updater(curator, updater, [refl_missing, refl_existing], rules)
    _validate_rulebank_only_not_strengthened(curator, updater, refl_rulebank_only, rules)
    _validate_compatibility()

    print("[DONE] verify_rule_issue_split passed all checks.")


if __name__ == "__main__":
    main()



