from __future__ import annotations

from typing import Any, Dict, List

from mace.config import ReflectorConfig
from mace.reflector import Reflector
from mace.schema import CaseContext, CaseSample, RegionObservation, Rule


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
            "lifecycle": {"owner": "verify_visual_adjudication"},
        }
    )


def _print_check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    suffix = f" | {detail}" if detail else ""
    print(f"[{status}] {name}{suffix}")


def _ensure(ok: bool, msg: str) -> None:
    if not ok:
        raise AssertionError(msg)


def _find_topic_row(out: Dict[str, Any], topic_hint: str) -> Dict[str, Any]:
    rows = out.get("rule_issue_records", []) if isinstance(out.get("rule_issue_records", []), list) else []
    for row in rows:
        if not isinstance(row, dict):
            continue
        t = str(row.get("topic", "")).strip().lower()
        if topic_hint in t:
            return row
    return {}


def _mk_sample(case_id: str, ref_report: str, finding_candidates: List[str] | None = None) -> CaseSample:
    ctx = CaseContext(
        case_id=case_id,
        finding_candidates=list(finding_candidates or []),
        visible_regions=["left_cpa", "right_cpa"],
        view_position="PA",
    )
    return CaseSample(
        case_id=case_id,
        image_path="",
        ref_report=ref_report,
        context=ctx,
    )


def main() -> None:
    reflector = Reflector(ReflectorConfig(mode="rule"))

    rule_obs = _mk_rule(
        "R_OBS_1",
        "pleural_effusion_reporting",
        "Report supported pleural effusion conservatively",
        0.72,
    )
    rule_guard = _mk_rule(
        "R_GUARD_1",
        "laterality_consistency",
        "Keep left-right laterality consistent",
        0.7,
    )

    # 1) observation case: text candidate + visual adjudication (from finding_candidates fallback)
    sample_obs = _mk_sample(
        "CASE_OBS",
        "Findings: Small left pleural effusion. Impression: Small left pleural effusion.",
        finding_candidates=["left pleural effusion", "left cpa blunting"],
    )
    out_obs = reflector.reflect_from_playbook(
        sample=sample_obs,
        pred_report="Findings: Lungs clear. Impression: No acute cardiopulmonary abnormality.",
        selected_rules=[rule_obs],
        used_rule_ids=[rule_obs.rule_id],
        rule_bank_rules=[rule_obs],
        evidence_regions=[],
        region_observations=[],
    )
    row_obs = _find_topic_row(out_obs, "pleural")
    ok_obs = (
        str(row_obs.get("rule_match_layer", "")).strip() == "observation"
        and str(row_obs.get("visual_grounding", "")).strip() in {"supported", "weak"}
        and str(row_obs.get("rule_issue_type", "")).strip() == "missing_rule"
        and not bool(row_obs.get("has_relevant_existing_rule", False))
    )
    _print_check(
        "Weak grounding stays conservative",
        ok_obs,
        f"grounding={row_obs.get('visual_grounding','')}, layer={row_obs.get('rule_match_layer','')}, issue={row_obs.get('rule_issue_type','')}",
    )
    _ensure(ok_obs, "Weakly grounded observation should not be strongly attributed as existing_rule_not_followed.")

    # 1b) supported case: keep strong existing-rule path when playbook rule exists
    obs_supported = RegionObservation.from_dict(
        {
            "region_id": "R1",
            "anatomical_tag": "left_cpa",
            "observation": "left pleural effusion with blunting",
            "suspected_findings": ["pleural effusion", "left cpa blunting"],
            "negative_findings": [],
            "confidence": 0.92,
            "supports_normality": False,
            "raw_model_output": "",
            "uncertainty": 0.1,
            "evidence_strength": "strong",
        }
    )
    out_supported = reflector.reflect_from_playbook(
        sample=sample_obs,
        pred_report="Findings: Lungs clear. Impression: No acute cardiopulmonary abnormality.",
        selected_rules=[rule_obs],
        used_rule_ids=[rule_obs.rule_id],
        rule_bank_rules=[rule_obs],
        evidence_regions=[],
        region_observations=[obs_supported],
    )
    row_supported = _find_topic_row(out_supported, "pleural")
    ok_supported = (
        str(row_supported.get("visual_grounding", "")).strip() == "supported"
        and str(row_supported.get("rule_issue_type", "")).strip() == "existing_rule_not_followed"
        and bool(row_supported.get("has_relevant_existing_rule", False))
    )
    _print_check(
        "Supported grounding keeps existing-rule path",
        ok_supported,
        f"grounding={row_supported.get('visual_grounding','')}, issue={row_supported.get('rule_issue_type','')}",
    )
    _ensure(ok_supported, "Supported observation should still allow existing_rule_not_followed.")

    # 2) guardrail case: laterality inconsistency should map to guardrail layer
    sample_guard = _mk_sample(
        "CASE_GUARD",
        "Findings: Left pleural effusion. Impression: Left pleural effusion.",
        finding_candidates=["left pleural effusion"],
    )
    out_guard = reflector.reflect_from_playbook(
        sample=sample_guard,
        pred_report="Findings: Right pleural effusion. Impression: Right pleural effusion.",
        selected_rules=[rule_guard],
        used_rule_ids=[rule_guard.rule_id],
        rule_bank_rules=[rule_guard],
        evidence_regions=[],
        region_observations=[],
    )
    row_guard = _find_topic_row(out_guard, "laterality")
    ok_guard = str(row_guard.get("rule_match_layer", "")).strip() == "guardrail"
    _print_check(
        "Guardrail fallback layer",
        ok_guard,
        f"topic={row_guard.get('topic','')}, layer={row_guard.get('rule_match_layer','')}",
    )
    _ensure(ok_guard, "Guardrail case did not stay in guardrail layer.")

    # 3) rulebank-only case: keep boundary (not existing_rule_not_followed)
    out_rb = reflector.reflect_from_playbook(
        sample=sample_obs,
        pred_report="Findings: Lungs clear. Impression: No acute cardiopulmonary abnormality.",
        selected_rules=[],
        used_rule_ids=[],
        rule_bank_rules=[rule_obs],
        evidence_regions=[],
        region_observations=[],
    )
    row_rb = _find_topic_row(out_rb, "pleural")
    ok_rb = (
        str(row_rb.get("rule_issue_type", "")).strip() == "missing_rule"
        and str(row_rb.get("matched_rule_source", "")).strip() == "rule_bank"
        and not bool(row_rb.get("has_relevant_existing_rule", False))
    )
    _print_check(
        "Rulebank-only boundary preserved",
        ok_rb,
        f"issue={row_rb.get('rule_issue_type','')}, source={row_rb.get('matched_rule_source','')}, has_existing={row_rb.get('has_relevant_existing_rule',False)}",
    )
    _ensure(ok_rb, "Rulebank-only case broke playbook/rulebank boundary.")

    # 4) no visual evidence: keep conservative fallback
    sample_unclear = _mk_sample(
        "CASE_UNCLEAR",
        "Findings: Small left pleural effusion. Impression: Small left pleural effusion.",
        finding_candidates=[],
    )
    out_unclear = reflector.reflect_from_playbook(
        sample=sample_unclear,
        pred_report="Findings: Lungs clear. Impression: No acute cardiopulmonary abnormality.",
        selected_rules=[rule_obs],
        used_rule_ids=[rule_obs.rule_id],
        rule_bank_rules=[rule_obs],
        evidence_regions=[],
        region_observations=[],
    )
    row_unclear = _find_topic_row(out_unclear, "pleural")
    ok_unclear = (
        str(row_unclear.get("visual_grounding", "")).strip() in {"unclear", "unsupported"}
        and str(row_unclear.get("attribution_mode", "")).strip() == "text_fallback"
    )
    _print_check(
        "No visual evidence fallback",
        ok_unclear,
        f"grounding={row_unclear.get('visual_grounding','')}, mode={row_unclear.get('attribution_mode','')}",
    )
    _ensure(ok_unclear, "No-evidence case should stay conservative.")

    # 5) tiny before/after signal: with support should have stronger, more focused matching than no-support
    ids_obs = [str(x).strip() for x in (row_obs.get("matched_rule_ids", []) or []) if str(x).strip()]
    ids_unclear = [str(x).strip() for x in (row_unclear.get("matched_rule_ids", []) or []) if str(x).strip()]
    ok_delta = len(ids_obs) >= len(ids_unclear)
    _print_check(
        "Small-sample improvement signal",
        ok_delta,
        f"matched_with_support={len(ids_obs)}, matched_without_support={len(ids_unclear)}",
    )
    _ensure(ok_delta, "Expected supported case to have at least as focused matching as unclear case.")

    print("[DONE] verify_visual_adjudication passed all checks.")


if __name__ == "__main__":
    main()

