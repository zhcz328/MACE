from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Set

from mace.api_client import call_chat_completions
from mace.config import ReflectorConfig
from mace.facts import diff_report_facts, extract_report_facts, infer_failure_mechanisms
from mace.schema import CaseSample, EvidenceRegion, ReflectionRecord, RegionObservation, Rule
from mace.utils import image_path_to_data_url, parse_json_object
from mace.validator import ValidationResult


FINDING_KEYWORDS = {
    "pleural_effusion": ["pleural effusion", "effusion"],
    "pneumothorax": ["pneumothorax"],
    "cardiomegaly": ["cardiomegaly", "cardiac silhouette is enlarged", "cardiomediastinal silhouette is enlarged"],
    "consolidation": ["consolidation", "airspace opacity"],
}


def _contains_label(report: str, label: str) -> bool:
    text = report.lower()
    kws = FINDING_KEYWORDS.get(label, [label.replace("_", " ")])
    return any(k in text for k in kws)


def _has_positive_side(report_low: str, side: str, finding_phrase: str) -> bool:
    sentences = re.split(r"[.;]", report_low)
    for sent in sentences:
        s = " " + sent.strip() + " "
        if f" {side} " not in s or finding_phrase not in s:
            continue
        if any(x in s for x in (" no ", " without ", " absent ", " negative for ")):
            continue
        return True
    return False


def detect_errors(pred: str, ref: str, sample: CaseSample) -> List[str]:
    errors: List[str] = []
    for cand in sample.context.finding_candidates:
        # normalize lateralized candidates
        base = cand
        if cand.endswith("_left") or cand.endswith("_right"):
            base = cand.rsplit("_", 1)[0]
        if _contains_label(ref, base) and not _contains_label(pred, base):
            errors.append(f"omission:{base}")

    pred_low = pred.lower()
    ref_low = ref.lower()
    for label in FINDING_KEYWORDS:
        if _contains_label(pred_low, label) and not _contains_label(ref_low, label):
            errors.append(f"possible_hallucination:{label}")

    for phrase in ("pleural effusion", "pneumothorax", "consolidation"):
        ref_left = _has_positive_side(ref_low, "left", phrase)
        ref_right = _has_positive_side(ref_low, "right", phrase)
        pred_left = _has_positive_side(pred_low, "left", phrase)
        pred_right = _has_positive_side(pred_low, "right", phrase)
        if (ref_left and pred_right and not pred_left) or (ref_right and pred_left and not pred_right):
            errors.append("laterality_mismatch")
            break
    return sorted(set(errors))


def _create_candidate_rule(sample: CaseSample, errors: List[str], cause: str) -> List[Dict]:
    if not errors:
        return []
    candidates: List[Dict] = []
    for err in errors:
        if err.startswith("omission:"):
            finding = err.split(":", 1)[1]
            rid = f"R-NEW-{finding.upper()}-{sample.case_id}"
            candidates.append(
                {
                    "rule_id": rid,
                    "rule_type": "error_correction_rule",
                    "subtype": "omission_fix",
                    "title": f"Mention {finding} when structural evidence supports it",
                    "priority": 0.65,
                    "status": "shadow",
                    "version": 1,
                    "scope": {
                        "anatomy": sample.context.visible_regions[:],
                        "view_position": [sample.context.view_position],
                    },
                    "conditions": {
                        "any": [
                            {
                                "field": "context.finding_candidates",
                                "op": "contains",
                                "value": finding,
                            }
                        ]
                    },
                    "instruction": {
                        "do": [f"Include explicit mention of {finding} in Findings or Impression."],
                        "dont": ["Do not omit clinically relevant positive finding."],
                        "template_hint": "",
                    },
                    "error_patterns": [err, cause],
                    "evidence": {
                        "created_from_cases": [sample.case_id],
                        "support": 1,
                        "success": 0,
                        "failure": 0,
                    },
                    "score": {"confidence": 0.55, "impact_delta_f1": 0.0, "hallucination_reduction": 0.0},
                    "lifecycle": {"owner": "mace_reflector_v1"},
                }
            )
        elif err.startswith("possible_hallucination:"):
            finding = err.split(":", 1)[1]
            rid = f"R-NEW-HALLU-{finding.upper()}-{sample.case_id}"
            candidates.append(
                {
                    "rule_id": rid,
                    "rule_type": "error_correction_rule",
                    "subtype": "hallucination_guard",
                    "title": f"Avoid unsupported {finding} claims",
                    "priority": 0.62,
                    "status": "shadow",
                    "version": 1,
                    "scope": {
                        "anatomy": sample.context.visible_regions[:],
                        "view_position": [sample.context.view_position],
                    },
                    "conditions": {
                        "all": [
                            {
                                "field": "context.finding_candidates",
                                "op": "not_contains",
                                "value": finding,
                            }
                        ]
                    },
                    "instruction": {
                        "do": [f"Only mention {finding} when supported by structural evidence."],
                        "dont": [f"Do not hallucinate {finding} in Findings or Impression."],
                        "template_hint": "",
                    },
                    "error_patterns": [err, cause],
                    "evidence": {
                        "created_from_cases": [sample.case_id],
                        "support": 1,
                        "success": 0,
                        "failure": 0,
                    },
                    "score": {"confidence": 0.5, "impact_delta_f1": 0.0, "hallucination_reduction": 0.0},
                    "lifecycle": {"owner": "mace_reflector_v1"},
                }
            )
        elif err == "laterality_mismatch":
            rid = f"R-NEW-LATERALITY-{sample.case_id}"
            candidates.append(
                {
                    "rule_id": rid,
                    "rule_type": "consistency_constraint",
                    "subtype": "laterality",
                    "title": "Keep left/right findings consistent with evidence and reference",
                    "priority": 0.7,
                    "status": "shadow",
                    "version": 1,
                    "scope": {
                        "anatomy": sample.context.visible_regions[:],
                        "view_position": [sample.context.view_position],
                    },
                    "conditions": {},
                    "instruction": {
                        "do": ["Use explicit laterality when abnormal finding is side-specific."],
                        "dont": ["Do not swap left and right findings."],
                        "template_hint": "",
                    },
                    "error_patterns": [err, cause],
                    "evidence": {
                        "created_from_cases": [sample.case_id],
                        "support": 1,
                        "success": 0,
                        "failure": 0,
                    },
                    "score": {"confidence": 0.55, "impact_delta_f1": 0.0, "hallucination_reduction": 0.0},
                    "lifecycle": {"owner": "mace_reflector_v1"},
                }
            )
    return candidates


def _summarize_differences(diffs: List[Dict]) -> Dict[str, int]:
    summary = {
        "clinical_mismatch": 0,
        "reporting_preference": 0,
        "non_actionable_difference": 0,
    }
    for row in diffs:
        typ = row.get("difference_type", "non_actionable_difference")
        if typ not in summary:
            typ = "non_actionable_difference"
        summary[typ] += 1
    return summary


def _select_learnable_errors(sample: CaseSample, diffs: List[Dict]) -> List[str]:
    candidate_set = set(sample.context.finding_candidates)
    learnable: List[str] = []
    for row in diffs:
        if row.get("difference_type") != "clinical_mismatch":
            continue
        obs = str(row.get("observation", "")).strip()
        op = row.get("fact_op", "")
        assertion = row.get("assertion", "")
        if not obs:
            continue
        if assertion != "present":
            continue
        support = "weak"
        if obs in candidate_set or any(x.startswith(obs + "_") for x in candidate_set):
            support = "strong"
        elif sample.context.visible_regions:
            support = "partial"
        if support in {"strong", "partial"}:
            if op == "omission":
                learnable.append(f"omission:{obs}")
            elif op == "commission":
                learnable.append(f"possible_hallucination:{obs}")
    return sorted(set(learnable))


NORMAL_TEMPLATE_PHRASES = [
    "normal chest x-ray",
    "no acute abnormality",
    "no acute cardiopulmonary abnormality",
    "no acute cardiopulmonary process",
]


def _normalize_topic(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    aliases = {
        "laterality": "laterality_consistency",
        "left_right": "laterality_consistency",
        "prior_comparison": "no_prior_comparison",
        "no_prior_comparison": "no_prior_comparison",
        "cardiomediastinal": "cardiomediastinal_consistency",
        "normal_report_overuse": "normal_template_overuse",
        "avoid_default_normal_report": "normal_template_overuse",
        "underreporting_subtle_finding": "underreporting_subtle_abnormality",
    }
    return aliases.get(s, s or "unspecified_topic")


def _rule_topic(rule: Rule) -> str:
    text = " ".join([rule.subtype or "", rule.title or "", rule.rule_id or ""]).lower()
    if "laterality" in text or ("left" in text and "right" in text):
        return "laterality_consistency"
    if "prior" in text:
        return "no_prior_comparison"
    if "cardio" in text or "mediast" in text:
        return "cardiomediastinal_consistency"
    if "effusion" in text or "pleura" in text:
        return "pleural_effusion_reporting"
    if "pneumothorax" in text:
        return "pneumothorax_reporting"
    if "consolidation" in text or "opacity" in text:
        return "consolidation_reporting"
    if rule.subtype:
        return _normalize_topic(rule.subtype)
    return _normalize_topic(rule.title)


def _contains_any(text: str, phrases: List[str]) -> bool:
    t = text.lower()
    return any(p in t for p in phrases)


def _kg_rule_suggestions_from_paths(
    *,
    pred_report: str,
    kg_paths: List[Dict[str, Any]] | None,
    kg_consistency: Dict[str, Any] | None,
) -> Dict[str, Any]:
    paths = [p for p in (kg_paths or []) if isinstance(p, dict)]
    if not paths:
        return {"kg_rule_suggestions": [], "kg_signal_count": 0, "kg_consistency_score": 0.0, "kg_notes": []}

    low = str(pred_report or "").lower()
    suggestions: Set[str] = set()
    notes: List[str] = []

    consistency_score = 0.0
    if isinstance(kg_consistency, dict):
        try:
            consistency_score = float(kg_consistency.get("consistency_score", 0.0))
        except Exception:
            consistency_score = 0.0

    for row in paths:
        try:
            score = float(row.get("match_score", 0.0))
        except Exception:
            score = 0.0
        if score < 0.5:
            continue
        diag = str(row.get("then_diagnosis", "")).strip().lower()
        if not diag:
            continue

        if "pleural_effusion" in diag:
            if not _contains_any(low, ["pleural effusion", "effusion", "costophrenic angle blunting", "pleural blunting"]):
                suggestions.add("kg_effusion_crosscheck_with_cpa_evidence")
                notes.append("kg suggests effusion pattern but report lacks pleural/cpa evidence wording")
        elif any(x in diag for x in ["pneumonia", "atelectasis", "consolidation"]):
            if not _contains_any(low, ["opacity", "consolidation", "airspace", "interstitial", "alveolar"]):
                suggestions.add("kg_opacity_crosscheck_with_lung_evidence")
                notes.append("kg suggests lung opacity-related pattern but report lacks opacity wording")
        elif any(x in diag for x in ["congestive_heart_failure", "pulmonary_edema", "edema"]):
            if not _contains_any(low, ["edema", "effusion", "cardiomegaly", "cardiomediastinal", "vascular congestion"]):
                suggestions.add("kg_cardiogenic_pattern_crosscheck")
                notes.append("kg suggests cardiogenic pattern but report lacks cardiogenic evidence wording")
        elif "pneumothorax" in diag:
            if not _contains_any(low, ["pneumothorax", "pleural line", "lucency"]):
                suggestions.add("kg_pneumothorax_crosscheck_with_pleural_signs")
                notes.append("kg suggests pneumothorax pattern but report lacks pleural-air wording")

    if consistency_score < 0.2 and paths:
        suggestions.add("kg_path_consistency_crosscheck_before_final_impression")
        notes.append("low kg consistency score indicates path-report mismatch risk")

    return {
        "kg_rule_suggestions": sorted(suggestions),
        "kg_signal_count": len(paths),
        "kg_consistency_score": float(consistency_score),
        "kg_notes": notes[:6],
    }


def _detect_topic_errors(pred_report: str, ref_report: str) -> List[Dict]:
    pred = pred_report.lower()
    ref = ref_report.lower()
    rows: List[Dict] = []

    for label, keywords in FINDING_KEYWORDS.items():
        pred_has = any(k in pred for k in keywords)
        ref_has = any(k in ref for k in keywords)
        if ref_has and not pred_has:
            rows.append(
                {
                    "error_type": "omission",
                    "topic": f"underreporting_{label}",
                    "detail": f"Omission of {label}",
                }
            )
        elif pred_has and not ref_has:
            rows.append(
                {
                    "error_type": "commission",
                    "topic": f"unsupported_{label}_reporting",
                    "detail": f"Unsupported mention of {label}",
                }
            )

    for phrase in ("pleural effusion", "pneumothorax", "consolidation"):
        ref_left = _has_positive_side(ref, "left", phrase)
        ref_right = _has_positive_side(ref, "right", phrase)
        pred_left = _has_positive_side(pred, "left", phrase)
        pred_right = _has_positive_side(pred, "right", phrase)
        if (ref_left and pred_right and not pred_left) or (ref_right and pred_left and not pred_right):
            rows.append(
                {
                    "error_type": "laterality_mismatch",
                    "topic": "laterality_consistency",
                    "detail": f"Laterality mismatch for {phrase}",
                }
            )
            break

    pred_normal = _contains_any(pred, NORMAL_TEMPLATE_PHRASES)
    ref_normal = _contains_any(ref, NORMAL_TEMPLATE_PHRASES)
    if pred_normal and not ref_normal:
        rows.append(
            {
                "error_type": "omission",
                "topic": "normal_template_overuse",
                "detail": "Pred report defaults to normal template while ref has non-normal findings",
            }
        )
        rows.append(
            {
                "error_type": "omission",
                "topic": "underreporting_subtle_abnormality",
                "detail": "Subtle abnormalities may be suppressed by normal-template report",
            }
        )

    # Findings/Impression contradiction in prediction.
    if "no " in pred and any(x in pred for x in ("effusion", "pneumothorax", "consolidation")) and \
            any(x in pred for x in ("small", "mild", "present")):
        rows.append(
            {
                "error_type": "contradiction",
                "topic": "findings_impression_contradiction",
                "detail": "Potential contradiction inside predicted report",
            }
        )
    return rows


def _count_errors(errors: List[Dict[str, Any]]) -> Dict[str, int]:
    summary = {"omission": 0, "commission": 0, "laterality_mismatch": 0, "contradiction": 0}
    for row in errors:
        et = str(row.get("error_type", "")).strip()
        if et in summary:
            summary[et] += 1
    return summary


def _build_error_summary(error_rows: List[Dict]) -> Dict[str, int]:
    summary = {"omission": 0, "commission": 0, "laterality_mismatch": 0, "contradiction": 0}
    for row in error_rows:
        typ = row.get("error_type", "")
        if typ in summary:
            summary[typ] += 1
    return summary


def _merge_notes(a: str, b: str) -> str:
    x = (a or "").strip()
    y = (b or "").strip()
    if x and y:
        return f"{x} {y}"
    return x or y


def _heuristic_profile_errors(pred_report: str, ref_report: str) -> List[Dict[str, Any]]:
    rows = _detect_topic_errors(pred_report=pred_report, ref_report=ref_report)
    out: List[Dict[str, Any]] = []
    for row in rows:
        err_type = str(row.get("error_type", "omission"))
        detail = str(row.get("detail", "")).strip()
        observation = str(row.get("topic", "")).replace("_", " ").strip() or "unspecified finding"
        impact = "medium"
        if "pneumothorax" in observation or err_type == "laterality_mismatch":
            impact = "high"
        if "normal_template_overuse" in str(row.get("topic", "")):
            impact = "low"
        difference_type = "clinical_mismatch"
        if "normal_template_overuse" in str(row.get("topic", "")):
            difference_type = "reporting_preference"
        out.append(
            {
                "error_type": err_type if err_type in {"omission", "commission", "laterality_mismatch", "contradiction"} else "omission",
                "observation": observation,
                "image_support": "uncertain",
                "impact": impact,
                "difference_type": difference_type,
                "detail": detail or observation,
            }
        )
    return out


def _match_rules_for_topics(topics: Set[str], rules: List[Rule]) -> Dict[str, List[str]]:
    by_topic: Dict[str, List[str]] = {}
    for topic in topics:
        by_topic[topic] = []
        for rule in rules:
            if _rule_topic(rule) == topic:
                by_topic[topic].append(rule.rule_id)
    return by_topic


def _sanitize_simple_reflection_api(resp: Dict, fallback: Dict) -> Dict:
    out = dict(fallback)
    for key in ("matched_rule_ids", "violated_rule_ids", "missing_rule_topics"):
        val = resp.get(key, out.get(key, []))
        if isinstance(val, list):
            out[key] = [str(x).strip() for x in val if str(x).strip()]

    err = resp.get("error_summary", out.get("error_summary", {}))
    if isinstance(err, dict):
        out["error_summary"] = {
            "omission": int(err.get("omission", 0)),
            "commission": int(err.get("commission", 0)),
            "laterality_mismatch": int(err.get("laterality_mismatch", 0)),
            "contradiction": int(err.get("contradiction", 0)),
        }

    notes = resp.get("notes", out.get("notes", ""))
    if isinstance(notes, str):
        out["notes"] = notes.strip()
    return out


def _build_region_aware_reflection_heuristic(
    *,
    case_id: str,
    pred_report: str,
    regions: List[EvidenceRegion],
    observations: List[RegionObservation],
) -> Dict[str, Any]:
    def _visual_lesson_from_map(
        *,
        candidate_rule_topic: str,
        issue: str,
        region_tag: str,
    ) -> Dict[str, str] | None:
        t = str(candidate_rule_topic or "").strip().lower()
        issue_l = str(issue or "").strip().lower()
        tag = str(region_tag or "").strip().lower()
        location = tag.replace("_", " ") if tag else "relevant thoracic region"
        support = "Pattern is region-supported with at least moderate confidence and no side/location contradiction."
        if any(x in t for x in ("consolidation", "opacity", "airspace")):
            return {
                "visual_pattern": "focal airspace opacity pattern",
                "distribution_or_location": location,
                "support_condition": support,
                "safe_report_action": "If supported, report focal airspace opacity; use consolidation wording only when clearly supported.",
                "avoid_overcall": "Do not jump directly to pneumonia diagnosis from local opacity pattern alone.",
            }
        if any(x in t for x in ("atelect", "lower_lung", "bibasal")):
            return {
                "visual_pattern": "bibasal low-volume linear/patchy opacity pattern",
                "distribution_or_location": location,
                "support_condition": support,
                "safe_report_action": "If supported, report bibasal atelectatic change wording.",
                "avoid_overcall": "Do not overcall infection when low-volume atelectatic pattern is more consistent.",
            }
        if any(x in t for x in ("effusion", "cpa", "costophrenic", "pleural")):
            return {
                "visual_pattern": "costophrenic angle blunting / pleural fluid pattern",
                "distribution_or_location": location,
                "support_condition": support,
                "safe_report_action": "If supported, use pleural effusion wording with side/location specificity.",
                "avoid_overcall": "Do not force broad exclusion when pleural fluid pattern remains plausible.",
            }
        if any(x in t for x in ("edema", "vascular", "congestion", "interstitial")):
            return {
                "visual_pattern": "diffuse vascular/interstitial congestion pattern",
                "distribution_or_location": location,
                "support_condition": support,
                "safe_report_action": "If supported, report vascular congestion; use pulmonary edema wording when appropriate.",
                "avoid_overcall": "Avoid strong etiology claims from pattern-only evidence.",
            }
        if any(x in t for x in ("cardiac", "cardiomediastinal", "cardiomegaly", "mediast")):
            return {
                "visual_pattern": "enlarged cardiac silhouette pattern",
                "distribution_or_location": "whole cardiomediastinal silhouette",
                "support_condition": support,
                "safe_report_action": "If supported, report enlarged cardiac silhouette using projection-aware phrasing.",
                "avoid_overcall": "Do not overcall cardiomegaly on AP portable projection alone.",
            }
        if any(x in t for x in ("device", "line", "tube", "picc", "enteric", "pacer")) or "line" in issue_l:
            return {
                "visual_pattern": "visible support device/line/tube pattern",
                "distribution_or_location": location,
                "support_condition": support,
                "safe_report_action": "If supported, report device presence and clinically relevant position.",
                "avoid_overcall": "Do not infer complications unless clearly supported by image evidence.",
            }
        if any(x in t for x in ("laterality", "side", "left", "right")):
            return {
                "visual_pattern": "laterality/location-specific abnormality pattern",
                "distribution_or_location": location,
                "support_condition": support,
                "safe_report_action": "If supported, keep laterality and anatomic location consistent in wording.",
                "avoid_overcall": "Do not swap left/right attribution or generalize side-specific findings.",
            }
        if any(x in t for x in ("interval", "new", "unchanged", "improved", "resolved")):
            return {
                "visual_pattern": "interval-change context pattern",
                "distribution_or_location": "longitudinal comparison context",
                "support_condition": "Comparison context is available and supports directional change wording.",
                "safe_report_action": "Preserve new/unchanged/improved/resolved wording only when supported.",
                "avoid_overcall": "Do not fabricate interval change without comparison support.",
            }
        return None

    def _has_lateral_claim(text: str, finding: str, side: str) -> bool:
        # Robust side-expression matching in free text.
        side_variants = {
            "left": [r"\bleft\b", r"\bleft[-\s]?sided\b", r"\bon the left\b", r"\bleft side\b"],
            "right": [r"\bright\b", r"\bright[-\s]?sided\b", r"\bon the right\b", r"\bright side\b"],
        }
        finding_variants = {
            "effusion": [r"pleural\s+effusion", r"\beffusion\b"],
            "pneumothorax": [r"\bpneumothorax\b"],
            "consolidation": [r"\bconsolidation\b", r"airspace\s+opacity", r"\bopacity\b"],
        }
        sides = side_variants.get(side, [rf"\b{re.escape(side)}\b"])
        finds = finding_variants.get(finding, [rf"\b{re.escape(finding)}\b"])
        for s_pat in sides:
            for f_pat in finds:
                # Accept either ordering: "left pleural effusion" or "effusion on the left".
                if re.search(rf"{s_pat}.{{0,40}}{f_pat}", text) or re.search(rf"{f_pat}.{{0,40}}{s_pat}", text):
                    return True
        return False

    def _is_key_region(tag: str) -> bool:
        return tag in {
            "left_cpa",
            "right_cpa",
            "left_lower_lung",
            "right_lower_lung",
            "cardiac_silhouette",
            "mediastinum",
        }

    def _obs_strength(obs: RegionObservation) -> str:
        s = str(getattr(obs, "evidence_strength", "weak") or "weak").lower().strip()
        return s if s in {"weak", "moderate", "strong"} else "weak"

    def _obs_laterality(obs: RegionObservation, reg: EvidenceRegion) -> str:
        cue = str(getattr(obs, "laterality_cue", "") or "").lower().strip()
        if cue in {"left", "right", "bilateral", "none"}:
            return cue
        return reg.laterality or "none"

    def _obs_location(obs: RegionObservation, reg: EvidenceRegion) -> str:
        cue = str(getattr(obs, "location_cue", "") or "").strip().lower()
        return cue or str(reg.anatomical_tag or "").lower()

    def _is_actionable_signal(obs: RegionObservation, reg: EvidenceRegion) -> bool:
        if not obs.suspected_findings:
            return False
        strength = _obs_strength(obs)
        uncertainty = float(getattr(obs, "uncertainty", max(0.0, 1.0 - float(obs.confidence))))
        high_priority = float(reg.priority) >= 0.85 or _is_key_region(reg.anatomical_tag)
        if strength == "strong" and uncertainty <= 0.7:
            return True
        if strength == "moderate" and uncertainty <= 0.5 and high_priority:
            return True
        return False

    pred_low = str(pred_report or "").lower()
    obs_by_id = {o.region_id: o for o in observations}
    missed_regions: List[str] = []
    misused_regions: List[str] = []
    unsupported_claims: List[str] = []
    region_to_error_map: List[Dict[str, str]] = []

    claims_no_effusion = "no pleural effusion" in pred_low or "no effusion" in pred_low
    claims_no_pneumothorax = "no pneumothorax" in pred_low
    claims_no_consolidation = "no focal consolidation" in pred_low or "no consolidation" in pred_low
    claims_no_cardiomegaly = "no cardiomegaly" in pred_low or "cardiomediastinal silhouette is within normal limits" in pred_low
    claims_normal = "no acute cardiopulmonary" in pred_low or "normal chest" in pred_low

    for reg in regions:
        obs = obs_by_id.get(reg.region_id)
        if not obs:
            continue
        obs_text = str(obs.observation or "").lower()
        suspected_text = " ".join(obs.suspected_findings or []).lower()
        obs_loc = _obs_location(obs, reg)
        is_high_priority = float(reg.priority) >= 0.85 or _is_key_region(reg.anatomical_tag)
        if reg.anatomical_tag in {"left_cpa", "right_cpa"} and claims_no_effusion:
            if ("blunting" in obs_text or "effusion" in suspected_text) and (
                _is_actionable_signal(obs, reg) or "blunting" in obs_text
            ):
                missed_regions.append(reg.region_id)
                unsupported_claims.append("No pleural effusion")
                region_to_error_map.append(
                    {
                        "region_id": reg.region_id,
                        "issue": (
                            "High-priority CPA evidence suggests possible pleural fluid but final report excludes effusion."
                            if is_high_priority
                            else "CPA evidence suggests possible pleural fluid but final report excludes effusion."
                        ),
                        "candidate_rule_topic": (
                            "require_high_priority_cpa_review_before_effusion_exclusion"
                            if is_high_priority
                            else "check_cpa_before_ruling_out_effusion"
                        ),
                    }
                )
        if "lung" in reg.anatomical_tag and claims_no_pneumothorax:
            if "pneumothorax" in suspected_text and _is_actionable_signal(obs, reg):
                missed_regions.append(reg.region_id)
                unsupported_claims.append("No pneumothorax")
                region_to_error_map.append(
                    {
                        "region_id": reg.region_id,
                        "issue": "Regional evidence suggests possible pneumothorax but final report excludes it.",
                        "candidate_rule_topic": "check_apices_and_pleural_margins_before_ruling_out_pneumothorax",
                    }
                )
        if "lung" in reg.anatomical_tag and claims_no_consolidation:
            if ("consolidation" in suspected_text or "opacity" in suspected_text) and _is_actionable_signal(obs, reg):
                missed_regions.append(reg.region_id)
                unsupported_claims.append("No focal consolidation")
                region_to_error_map.append(
                    {
                        "region_id": reg.region_id,
                        "issue": "Lung region suggests focal opacity/consolidation but final report excludes consolidation.",
                        "candidate_rule_topic": "require_lung_region_crosscheck_before_excluding_consolidation",
                    }
                )
        if reg.anatomical_tag in {"cardiac_silhouette", "mediastinum"} and claims_no_cardiomegaly:
            if (
                "cardiomegaly" in suspected_text
                or "widening" in suspected_text
                or "enlarged" in obs_text
                or "cardiac" in obs_loc
            ) and _is_actionable_signal(obs, reg):
                missed_regions.append(reg.region_id)
                unsupported_claims.append("No cardiomegaly")
                region_to_error_map.append(
                    {
                        "region_id": reg.region_id,
                        "issue": "Cardiomediastinal region evidence conflicts with no-cardiomegaly claim.",
                        "candidate_rule_topic": "verify_cardiomediastinal_evidence_before_no_cardiomegaly",
                    }
                )
        if claims_normal and _is_actionable_signal(obs, reg):
            misused_regions.append(reg.region_id)
            unsupported_claims.append("No acute cardiopulmonary abnormality")
            region_to_error_map.append(
                {
                    "region_id": reg.region_id,
                    "issue": "Definitive normal conclusion conflicts with regional suspicious finding(s).",
                    "candidate_rule_topic": "avoid_definitive_normal_with_supported_regional_abnormality",
                }
            )

    # Laterality attribution: side-specific claim should be backed by same-side regions.
    lateral_pairs = [
        ("effusion", "left", {"left_cpa", "left_lower_lung"}),
        ("effusion", "right", {"right_cpa", "right_lower_lung"}),
        ("pneumothorax", "left", {"left_lung", "left_upper_lung", "left_lower_lung"}),
        ("pneumothorax", "right", {"right_lung", "right_upper_lung", "right_lower_lung"}),
        ("consolidation", "left", {"left_lung", "left_lower_lung", "left_upper_lung"}),
        ("consolidation", "right", {"right_lung", "right_lower_lung", "right_upper_lung"}),
    ]
    for finding, side, expected_tags in lateral_pairs:
        phrase = f"{side} {finding}"
        if not _has_lateral_claim(pred_low, finding=finding, side=side):
            continue
        side_regions = [r for r in regions if r.anatomical_tag in expected_tags]
        side_support = False
        for reg in side_regions:
            obs = obs_by_id.get(reg.region_id)
            if not obs:
                continue
            suspected_text = " ".join(obs.suspected_findings or []).lower()
            obs_lat = _obs_laterality(obs, reg)
            obs_loc = _obs_location(obs, reg)
            if finding in suspected_text and _is_actionable_signal(obs, reg) and (
                obs_lat in {side, "bilateral", "none"} or side in obs_loc
            ):
                side_support = True
                break
        if not side_support and side_regions:
            unsupported_claims.append(phrase)
            for reg in side_regions:
                missed_regions.append(reg.region_id)
                region_to_error_map.append(
                    {
                        "region_id": reg.region_id,
                        "issue": f"Side-specific claim '{phrase}' lacks same-side region support.",
                        "candidate_rule_topic": "laterality_region_consistency_check",
                    }
                )

    # Multi-region support for definitive normal conclusion.
    if claims_normal:
        supporting_negative_regions = [
            o.region_id for o in observations if bool(o.supports_normality) and float(o.confidence) >= 0.6
        ]
        if len(set(supporting_negative_regions)) < 3:
            unsupported_claims.append("No acute cardiopulmonary abnormality")
            region_to_error_map.append(
                {
                    "region_id": supporting_negative_regions[0] if supporting_negative_regions else "",
                    "issue": "Definitive normal conclusion lacks multi-region negative support.",
                    "candidate_rule_topic": "require_multi_region_negative_support_for_normal_conclusion",
                }
            )

    # remove invalid empty region links
    valid_ids = {r.region_id for r in regions}
    region_to_error_map = [
        row for row in region_to_error_map if str(row.get("region_id", "")).strip() in valid_ids
    ]
    region_tag_by_id = {r.region_id: str(r.anatomical_tag or "").strip().lower() for r in regions}
    visual_lessons: List[Dict[str, str]] = []
    seen_lesson_keys: Set[str] = set()
    for row in region_to_error_map:
        rid = str(row.get("region_id", "")).strip()
        lesson = _visual_lesson_from_map(
            candidate_rule_topic=str(row.get("candidate_rule_topic", "")).strip(),
            issue=str(row.get("issue", "")).strip(),
            region_tag=region_tag_by_id.get(rid, ""),
        )
        if not lesson:
            continue
        key = "|".join(
            [
                lesson.get("visual_pattern", ""),
                lesson.get("distribution_or_location", ""),
                lesson.get("safe_report_action", ""),
            ]
        ).strip().lower()
        if key and key not in seen_lesson_keys:
            seen_lesson_keys.add(key)
            visual_lessons.append(lesson)

    return {
        "case_id": case_id,
        "missed_regions": sorted(set(missed_regions)),
        "misused_regions": sorted(set(misused_regions)),
        "unsupported_claims": sorted(set(unsupported_claims)),
        "region_to_error_map": region_to_error_map,
        "visual_lessons": visual_lessons,
        "region_rule_suggestions": sorted(
            {
                str(x.get("candidate_rule_topic", "")).strip()
                for x in region_to_error_map
                if str(x.get("candidate_rule_topic", "")).strip()
            }
        ),
    }


class Reflector:
    def __init__(self, cfg: ReflectorConfig | None = None):
        self.cfg = cfg or ReflectorConfig()

    def _call_api(self, payload: Dict) -> Dict:
        raw, _ = call_chat_completions(
            api_base=self.cfg.api_base,
            api_key=self.cfg.api_key,
            payload=payload,
            timeout=self.cfg.timeout,
            retries=self.cfg.retries,
            backoff_seconds=1.2,
            caller="Reflector API",
        )
        try:
            return parse_json_object(raw)
        except Exception as parse_exc:
            preview = raw.replace("\n", " ")[:800]
            raise RuntimeError(
                f"Reflector response is not valid JSON object: {parse_exc}; raw_preview={preview}"
            ) from parse_exc

    @staticmethod
    def _sanitize_region_aware_reflection(
        *,
        case_id: str,
        resp: Dict[str, Any],
        valid_region_ids: Set[str],
        fallback: Dict[str, Any],
    ) -> Dict[str, Any]:
        out = dict(fallback)
        if not isinstance(resp, dict):
            return out

        for key in ("missed_regions", "misused_regions", "unsupported_claims", "region_rule_suggestions"):
            val = resp.get(key, out.get(key, []))
            if isinstance(val, list):
                clean = [str(x).strip() for x in val if str(x).strip()]
                if key in {"missed_regions", "misused_regions"}:
                    clean = [x for x in clean if x in valid_region_ids]
                out[key] = sorted(set(clean))

        lessons_raw = resp.get("visual_lessons", out.get("visual_lessons", []))
        clean_lessons: List[Dict[str, str]] = []
        if isinstance(lessons_raw, list):
            for row in lessons_raw:
                if not isinstance(row, dict):
                    continue
                item = {
                    "visual_pattern": str(row.get("visual_pattern", "")).strip(),
                    "distribution_or_location": str(row.get("distribution_or_location", "")).strip(),
                    "support_condition": str(row.get("support_condition", "")).strip(),
                    "safe_report_action": str(row.get("safe_report_action", "")).strip(),
                    "avoid_overcall": str(row.get("avoid_overcall", "")).strip(),
                }
                if not item["visual_pattern"] or not item["safe_report_action"]:
                    continue
                clean_lessons.append(item)
        out["visual_lessons"] = clean_lessons

        maps = resp.get("region_to_error_map", out.get("region_to_error_map", []))
        clean_maps: List[Dict[str, str]] = []
        if isinstance(maps, list):
            for row in maps:
                if not isinstance(row, dict):
                    continue
                rid = str(row.get("region_id", "")).strip()
                if not rid or rid not in valid_region_ids:
                    continue
                issue = str(row.get("issue", "")).strip()
                topic = str(row.get("candidate_rule_topic", "")).strip()
                clean_maps.append(
                    {
                        "region_id": rid,
                        "issue": issue,
                        "candidate_rule_topic": topic,
                    }
                )
        out["region_to_error_map"] = clean_maps
        out["case_id"] = case_id
        return out

    def _reflect_region_aware(
        self,
        *,
        sample: CaseSample,
        pred_report: str,
        evidence_regions: List[EvidenceRegion],
        region_observations: List[RegionObservation],
    ) -> Dict[str, Any]:
        fallback = _build_region_aware_reflection_heuristic(
            case_id=sample.case_id,
            pred_report=pred_report,
            regions=evidence_regions,
            observations=region_observations,
        )
        if self.cfg.mode != "api" or not self.cfg.model_name:
            return fallback

        prompt = """You are a thoracic radiology region-aware reflector.
Given predicted report + region evidence, return JSON only with keys:
case_id, missed_regions, misused_regions, unsupported_claims, region_to_error_map, region_rule_suggestions, visual_lessons.

Definitions:
- missed_regions: region_ids that should influence report but were ignored.
- misused_regions: region_ids whose evidence was over-claimed or misinterpreted.
- unsupported_claims: report claims lacking sufficient region evidence.
- region_to_error_map: list of {region_id, issue, candidate_rule_topic}.
- region_rule_suggestions: concise normalized rule topics inferred from errors.
- visual_lessons: list of objects with keys:
  visual_pattern, distribution_or_location, support_condition, safe_report_action, avoid_overcall
  where safe_report_action should be conservative report wording guidance (not strong disease diagnosis).
Do not output markdown."""
        payload = {
            "case_id": sample.case_id,
            "pred_report": pred_report,
            "regions": [r.to_dict() for r in evidence_regions],
            "region_observations": [o.to_dict() for o in region_observations],
        }
        req = {
            "model": self.cfg.model_name,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "stream": False,
        }
        try:
            resp = self._call_api(req)
            return self._sanitize_region_aware_reflection(
                case_id=sample.case_id,
                resp=resp if isinstance(resp, dict) else {},
                valid_region_ids={r.region_id for r in evidence_regions},
                fallback=fallback,
            )
        except Exception:
            return fallback

    @staticmethod
    def _sanitize_phase1_profile(case_id: str, resp: Dict[str, Any]) -> Dict[str, Any]:
        valid_error_type = {"omission", "commission", "laterality_mismatch", "contradiction"}
        valid_image_support = {"supported", "partially_supported", "uncertain", "not_supported"}
        valid_impact = {"high", "medium", "low"}
        valid_diff = {"clinical_mismatch", "reporting_preference", "non_actionable_difference"}

        errors_raw = resp.get("errors", [])
        clean_errors: List[Dict[str, Any]] = []
        if isinstance(errors_raw, list):
            for row in errors_raw:
                if not isinstance(row, dict):
                    continue
                error_type = str(row.get("error_type", "")).strip()
                if error_type not in valid_error_type:
                    continue
                image_support = str(row.get("image_support", "uncertain")).strip()
                if image_support not in valid_image_support:
                    image_support = "uncertain"
                impact = str(row.get("impact", "low")).strip()
                if impact not in valid_impact:
                    impact = "low"
                difference_type = str(row.get("difference_type", "clinical_mismatch")).strip()
                if difference_type not in valid_diff:
                    difference_type = "clinical_mismatch"
                observation = str(row.get("observation", "")).strip()
                detail = str(row.get("detail", "")).strip()
                clean_errors.append(
                    {
                        "error_type": error_type,
                        "observation": observation,
                        "image_support": image_support,
                        "impact": impact,
                        "difference_type": difference_type,
                        "detail": detail or observation,
                    }
                )
        return {
            "case_id": case_id,
            "errors": clean_errors,
            "error_summary": _count_errors(clean_errors),
            "notes": str(resp.get("notes", "")).strip(),
        }

    @staticmethod
    def _compress_rule_bank(rules: List[Rule]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for r in rules:
            out.append(
                {
                    "rule_id": r.rule_id,
                    "subtype": r.subtype,
                    "title": r.title,
                    "status": r.status,
                    "DO": r.instruction.do,
                    "DONT": r.instruction.dont,
                    "error_patterns": r.error_patterns,
                }
            )
        return out

    @staticmethod
    def _sanitize_phase2_map(
        case_id: str,
        resp: Dict[str, Any],
        rules: List[Rule],
    ) -> Dict[str, Any]:
        def _rule_covers_topic(topic: str, rule: Rule) -> bool:
            topic_n = _normalize_topic(topic)
            rule_topics: Set[str] = {_rule_topic(rule)}
            if rule.subtype:
                rule_topics.add(_normalize_topic(rule.subtype))
            if rule.title:
                rule_topics.add(_normalize_topic(rule.title))
            for pat in rule.error_patterns or []:
                rule_topics.add(_normalize_topic(str(pat)))
            if topic_n in rule_topics:
                return True
            topic_words = [w for w in topic_n.split("_") if w]
            hay = " ".join(
                [
                    str(rule.subtype or ""),
                    str(rule.title or ""),
                    " ".join([str(x) for x in (rule.error_patterns or [])]),
                ]
            ).lower()
            return all(w in hay for w in topic_words) if topic_words else False

        existing_ids = {r.rule_id for r in rules}
        matched_raw = resp.get("matched_rule_ids", [])
        violated_raw = resp.get("violated_rule_ids", [])
        missing_raw = resp.get("missing_rule_topics", [])

        matched = []
        if isinstance(matched_raw, list):
            matched = [rid for rid in [str(x).strip() for x in matched_raw] if rid in existing_ids]
        matched = sorted(set(matched))

        violated = []
        if isinstance(violated_raw, list):
            violated = [rid for rid in [str(x).strip() for x in violated_raw] if rid in set(matched)]
        violated = sorted(set(violated))

        missing: List[str] = []
        if isinstance(missing_raw, list):
            missing = [_normalize_topic(str(x)) for x in missing_raw if str(x).strip()]
        # Prefer existing rule reuse: drop topics that directly map to matched rule topics.
        matched_topics = {_rule_topic(r) for r in rules if r.rule_id in set(matched)}
        missing = [t for t in missing if t not in matched_topics]
        # Full coverage check against whole rule_bank (subtype/title/error_patterns/topic alias).
        converted_match_ids: Set[str] = set()
        unresolved_missing: List[str] = []
        for t in missing:
            hits = [r.rule_id for r in rules if _rule_covers_topic(t, r)]
            if hits:
                converted_match_ids.update(hits)
            else:
                unresolved_missing.append(t)
        if converted_match_ids:
            matched = sorted(set(matched).union(converted_match_ids))
            # keep violated as subset; do not auto-add converted rules into violated
            violated = sorted([rid for rid in violated if rid in set(matched)])
        missing = unresolved_missing
        missing = sorted(set(missing))[:3]

        return {
            "case_id": case_id,
            "matched_rule_ids": matched,
            "violated_rule_ids": violated,
            "missing_rule_topics": missing,
            "notes": str(resp.get("notes", "")).strip(),
        }

    def reflect_phase1_profile(
        self,
        *,
        sample: CaseSample,
        pred_report: str,
    ) -> Dict[str, Any]:
        image_path = sample.image_path or sample.context.image_path
        support_path = (sample.context.segmentation_paths or [""])[0] if sample.context.segmentation_paths else ""
        ref_report = sample.ref_report or sample.context.extra.get("ref_report", "")
        prompt = """You are a thoracic radiology error profiler.

You are given:
- Image 1: the original frontal chest X-ray
- Image 2: a support image (secondary evidence only)
- pred_report: the model-generated report
- ref_report: the reference report

Your task is ONLY to identify clinically meaningful differences between pred_report and ref_report, grounded in the image evidence.

Important:
- Use Image 1 as the primary evidence.
- Use Image 2 only as supporting evidence if helpful.
- Do not rewrite the report.
- Do not map to rules.
- Do not propose missing_rule_topics.
- Do not generate rule objects.

For each error, output:
- error_type: one of ["omission", "commission", "laterality_mismatch", "contradiction"]
- observation: short finding description
- image_support: one of ["supported", "partially_supported", "uncertain", "not_supported"]
- impact: one of ["high", "medium", "low"]
- difference_type: one of ["clinical_mismatch", "reporting_preference", "non_actionable_difference"]
- detail: short explanation

Return JSON only with this exact schema:
{
  "case_id": "string",
  "errors": [
    {
      "error_type": "omission|commission|laterality_mismatch|contradiction",
      "observation": "string",
      "image_support": "supported|partially_supported|uncertain|not_supported",
      "impact": "high|medium|low",
      "difference_type": "clinical_mismatch|reporting_preference|non_actionable_difference",
      "detail": "string"
    }
  ],
  "error_summary": {
    "omission": 0,
    "commission": 0,
    "laterality_mismatch": 0,
    "contradiction": 0
  },
  "notes": "short string"
}

Be conservative.
Do not treat wording-only differences as major clinical errors.
Do not output markdown."""
        user_payload = {
            "case_id": sample.case_id,
            "pred_report": pred_report,
            "ref_report": ref_report,
        }
        content: List[Dict[str, Any]] = [{"type": "text", "text": json.dumps(user_payload, ensure_ascii=False)}]
        for p in [image_path, support_path]:
            data_url = image_path_to_data_url(p)
            if data_url:
                content.append({"type": "image_url", "image_url": {"url": data_url}})
        req = {
            "model": self.cfg.model_name,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": content},
            ],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "stream": False,
        }
        out = self._call_api(req)
        return self._sanitize_phase1_profile(sample.case_id, out if isinstance(out, dict) else {})

    def reflect_phase2_map_rules(
        self,
        *,
        sample: CaseSample,
        pred_report: str,
        phase1_profile: Dict[str, Any],
        rule_bank_rules: List[Rule],
    ) -> Dict[str, Any]:
        ref_report = sample.ref_report or sample.context.extra.get("ref_report", "")
        prompt = """You are a thoracic radiology rule-mapping reflector.

You are given:
- pred_report
- ref_report
- phase1_errors: structured clinically meaningful error analysis
- rule_bank: existing rules

Your job is:
1. For each phase1 error, first determine whether it is already covered by one or more existing rules in rule_bank.
2. Reuse existing rule_ids whenever possible.
3. Only if no existing rule reasonably covers the error, propose a concise missing_rule_topic.
4. Be conservative with missing_rule_topics.
5. Prefer existing rule reuse over inventing new topics.

Definitions:
- matched_rule_ids: rule_bank rule_ids relevant to the detected errors
- violated_rule_ids: subset of matched_rule_ids that are clearly violated by the predicted report
- missing_rule_topics: concise uncovered rule topics only for errors that cannot be mapped to any existing rule

Requirements:
- violated_rule_ids must be a subset of matched_rule_ids
- missing_rule_topics should be short, normalized topic names
- Reuse rule_bank subtype naming style whenever possible
- Treat rule_bank.error_patterns as aliases for matching
- Do not propose a missing topic if an existing rule already covers the error

Return JSON only with this exact schema:
{
  "case_id": "string",
  "matched_rule_ids": ["string"],
  "violated_rule_ids": ["string"],
  "missing_rule_topics": ["string"],
  "notes": "short string"
}

Do not output markdown."""
        user_payload = {
            "case_id": sample.case_id,
            "pred_report": pred_report,
            "ref_report": ref_report,
            "phase1_profile": phase1_profile,
            "rule_bank": self._compress_rule_bank(rule_bank_rules),
        }
        req = {
            "model": self.cfg.model_name,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "stream": False,
        }
        out = self._call_api(req)
        return self._sanitize_phase2_map(
            sample.case_id,
            out if isinstance(out, dict) else {},
            rule_bank_rules,
        )

    @staticmethod
    def _heuristic_map_rules_from_phase1(
        *,
        case_id: str,
        phase1_profile: Dict[str, Any],
        rules: List[Rule],
    ) -> Dict[str, Any]:
        def _rule_matches_topic(topic_hint: str, rule: Rule) -> bool:
            t = _normalize_topic(topic_hint)
            if _rule_topic(rule) == t:
                return True
            fields = [rule.subtype or "", rule.title or ""] + [str(x) for x in (rule.error_patterns or [])]
            norm_fields = {_normalize_topic(x) for x in fields if str(x).strip()}
            if t in norm_fields:
                return True
            hay = " ".join(fields).lower()
            return all(w in hay for w in t.split("_") if w)

        def _is_style_rule(rule: Rule) -> bool:
            text = " ".join(
                [rule.subtype or "", rule.title or ""] + [str(x) for x in (rule.error_patterns or [])]
            ).lower()
            style_words = ["style", "wording", "format", "template", "preference"]
            return any(w in text for w in style_words)

        def _is_violated(err_type: str, rule: Rule) -> bool:
            text = " ".join(
                [rule.subtype or "", rule.title or ""] + [str(x) for x in (rule.error_patterns or [])]
            ).lower()
            if _is_style_rule(rule):
                return False
            if err_type == "laterality_mismatch" and "laterality" in text:
                return True
            if err_type == "omission":
                if "report_visible" in text:
                    return True
                if any(w in text for w in ["report", "mention", "include"]) and "avoid_unsupported" not in text:
                    return True
            if err_type == "commission":
                if "avoid_unsupported" in text:
                    return True
                if "unsupported" in text and "avoid" in text:
                    return True
            return False

        errors = phase1_profile.get("errors", []) if isinstance(phase1_profile, dict) else []
        matched: Set[str] = set()
        violated: Set[str] = set()
        missing: List[str] = []
        for row in errors if isinstance(errors, list) else []:
            if not isinstance(row, dict):
                continue
            obs = str(row.get("observation", "")).lower()
            detail = str(row.get("detail", "")).lower()
            err_type = str(row.get("error_type", "")).lower()
            topic_hint = "underreporting_subtle_abnormality"
            if "pneumothorax" in obs or "pneumothorax" in detail:
                topic_hint = "pneumothorax_reporting"
            elif "effusion" in obs or "effusion" in detail:
                topic_hint = "pleural_effusion_reporting"
            elif "cardio" in obs or "cardio" in detail:
                topic_hint = "cardiomediastinal_consistency"
            elif err_type == "laterality_mismatch":
                topic_hint = "laterality_consistency"
            hit_rules = [r for r in rules if _rule_matches_topic(topic_hint, r)]
            hit = [r.rule_id for r in hit_rules]
            if hit:
                matched.update(hit)
                for r in hit_rules:
                    if _is_violated(err_type, r):
                        violated.add(r.rule_id)
            else:
                missing.append(topic_hint)
        matched_list = sorted(matched)
        return {
            "case_id": case_id,
            "matched_rule_ids": matched_list,
            "violated_rule_ids": sorted([rid for rid in violated if rid in set(matched_list)]),
            "missing_rule_topics": sorted(set([_normalize_topic(x) for x in missing]))[:3],
            "notes": "phase2 heuristic fallback",
        }

    def _reflect_rule(
        self,
        sample: CaseSample,
        pred_report: str,
        ref_report: str,
        retrieved_rules: List[Rule],
        used_rule_ids: List[str],
        validator: ValidationResult,
    ) -> ReflectionRecord:
        pred_facts = extract_report_facts(pred_report)
        ref_facts = extract_report_facts(ref_report)
        fact_differences = diff_report_facts(pred_facts, ref_facts)
        error_summary = _summarize_differences(fact_differences)
        failure_mechanisms = infer_failure_mechanisms(
            fact_differences, sample.context.finding_candidates
        )
        learnable_errors = _select_learnable_errors(sample, fact_differences)
        legacy_errors = detect_errors(pred_report, ref_report, sample)
        errors = sorted(set(learnable_errors + legacy_errors))
        applicable_rule_ids = [r.rule_id for r in retrieved_rules]

        if errors and not applicable_rule_ids:
            cause = "missing_rule"
        elif errors and set(applicable_rule_ids).isdisjoint(set(used_rule_ids)):
            cause = "retrieval_miss"
        elif errors and validator.violated_rule_ids:
            cause = "generation_noncompliance"
        elif errors:
            cause = "bad_rule"
        else:
            cause = "no_major_error"

        candidate_rules = _create_candidate_rule(sample, learnable_errors, cause)
        return ReflectionRecord(
            case_id=sample.case_id,
            cause=cause,
            errors=errors,
            violated_rule_ids=validator.violated_rule_ids,
            error_summary=error_summary,
            fact_differences=fact_differences,
            failure_mechanisms=failure_mechanisms,
            candidate_rules=candidate_rules,
        )

    @staticmethod
    def _sanitize_response(case_id: str, resp: Dict, fallback: ReflectionRecord) -> ReflectionRecord:
        valid_causes = {
            "missing_rule",
            "retrieval_miss",
            "bad_rule",
            "generation_noncompliance",
            "no_major_error",
        }
        cause = resp.get("cause", fallback.cause)
        if cause not in valid_causes:
            cause = fallback.cause
        errors = resp.get("errors", fallback.errors)
        if not isinstance(errors, list):
            errors = fallback.errors
        violated = resp.get("violated_rule_ids", fallback.violated_rule_ids)
        if not isinstance(violated, list):
            violated = fallback.violated_rule_ids
        err_summary = resp.get("error_summary", fallback.error_summary)
        if not isinstance(err_summary, dict):
            err_summary = fallback.error_summary
        fact_diffs = resp.get("fact_differences", fallback.fact_differences)
        if not isinstance(fact_diffs, list):
            fact_diffs = fallback.fact_differences
        mechanisms = resp.get("failure_mechanisms", fallback.failure_mechanisms)
        if not isinstance(mechanisms, list):
            mechanisms = fallback.failure_mechanisms
        cand = resp.get("candidate_rules", fallback.candidate_rules)
        if not isinstance(cand, list):
            cand = fallback.candidate_rules
        return ReflectionRecord(
            case_id=case_id,
            cause=cause,
            errors=errors,
            violated_rule_ids=violated,
            error_summary=err_summary,
            fact_differences=fact_diffs,
            failure_mechanisms=mechanisms,
            candidate_rules=cand,
        )

    @staticmethod
    def _sanitize_prompt_candidate_rules(rows: List, fallback_rows: List[Dict]) -> List[Dict]:
        if not isinstance(rows, list):
            return fallback_rows
        clean: List[Dict] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            rid = str(row.get("rule_id", "")).strip()
            if not rid:
                continue
            rule = {
                "rule_id": rid,
                "version": str(row.get("version", "1")),
                "source": str(row.get("source", "reflector_api")),
                "anatomy_scope": row.get("anatomy_scope", []),
                "view_scope": row.get("view_scope", []),
                "action_type": str(row.get("action_type", "error_correction")),
                "trigger_conditions": row.get("trigger_conditions", {}),
                "DO": row.get("DO", []),
                "DONT": row.get("DONT", []),
                "exception_conditions": row.get("exception_conditions", []),
                "conflict_group": str(row.get("conflict_group", "")),
                "priority": int(row.get("priority", 60)),
                "confidence": float(row.get("confidence", 0.6)),
                "status": str(row.get("status", "shadow")),
            }
            if not isinstance(rule["anatomy_scope"], list):
                rule["anatomy_scope"] = []
            if not isinstance(rule["view_scope"], list):
                rule["view_scope"] = []
            if not isinstance(rule["trigger_conditions"], dict):
                rule["trigger_conditions"] = {}
            if not isinstance(rule["DO"], list):
                rule["DO"] = []
            if not isinstance(rule["DONT"], list):
                rule["DONT"] = []
            if not isinstance(rule["exception_conditions"], list):
                rule["exception_conditions"] = []
            if rule["status"] not in {"active", "shadow", "deprecated"}:
                rule["status"] = "shadow"
            rule["priority"] = max(0, min(100, rule["priority"]))
            rule["confidence"] = max(0.0, min(1.0, rule["confidence"]))
            clean.append(rule)
        return clean

    @staticmethod
    def _sanitize_prompt_reflection(resp: Dict, fallback: Dict) -> Dict:
        valid_causes = {"missing_rule", "retrieval_miss", "bad_rule", "generation_noncompliance", "no_major_error"}
        out = dict(fallback)
        cause = resp.get("cause", fallback["cause"])
        if cause in valid_causes:
            out["cause"] = cause

        errors = resp.get("errors", fallback["errors"])
        if isinstance(errors, list):
            normalized_errors: List[str] = []
            for e in errors:
                if isinstance(e, str):
                    txt = e.strip()
                elif isinstance(e, dict):
                    txt = str(e.get("error") or e.get("description") or e.get("type") or "").strip()
                else:
                    txt = ""
                if txt:
                    normalized_errors.append(txt)
            out["errors"] = normalized_errors if normalized_errors else fallback["errors"]

        err_summary = resp.get("error_summary", fallback["error_summary"])
        if isinstance(err_summary, dict):
            out["error_summary"] = {
                "clinical_mismatch": int(err_summary.get("clinical_mismatch", 0)),
                "reporting_preference": int(err_summary.get("reporting_preference", 0)),
                "non_actionable_difference": int(err_summary.get("non_actionable_difference", 0)),
            }

        diffs = resp.get("fact_differences", fallback["fact_differences"])
        if isinstance(diffs, list):
            normalized_diffs: List[Dict] = []
            for row in diffs:
                if not isinstance(row, dict):
                    continue
                diff_type = str(row.get("difference_type", "non_actionable_difference"))
                if diff_type not in {"clinical_mismatch", "reporting_preference", "non_actionable_difference"}:
                    diff_type = "non_actionable_difference"
                fact_op = str(row.get("fact_op", "none"))
                if fact_op not in {"omission", "commission", "none"}:
                    fact_op = "none"
                assertion = str(row.get("assertion", "none"))
                if assertion not in {"present", "absent", "uncertain", "none"}:
                    assertion = "none"
                impact = str(row.get("impact", "low"))
                if impact not in {"high", "medium", "low"}:
                    impact = "low"
                normalized_diffs.append(
                    {
                        "difference_type": diff_type,
                        "fact_op": fact_op,
                        "observation": str(row.get("observation", "")).strip(),
                        "assertion": assertion,
                        "impact": impact,
                    }
                )
            out["fact_differences"] = normalized_diffs if normalized_diffs else fallback["fact_differences"]

        mechanisms = resp.get("failure_mechanisms", fallback["failure_mechanisms"])
        if isinstance(mechanisms, list):
            out["failure_mechanisms"] = [str(x).strip() for x in mechanisms if str(x).strip()]

        violated = resp.get("violated_rule_ids", fallback["violated_rule_ids"])
        if isinstance(violated, list):
            out["violated_rule_ids"] = [str(x).strip() for x in violated if str(x).strip()]

        out["candidate_rules"] = Reflector._sanitize_prompt_candidate_rules(
            resp.get("candidate_rules", fallback["candidate_rules"]),
            fallback["candidate_rules"],
        )
        return out

    def _reflect_api(
        self,
        sample: CaseSample,
        pred_report: str,
        ref_report: str,
        retrieved_rules: List[Rule],
        used_rule_ids: List[str],
        validator: ValidationResult,
    ) -> ReflectionRecord:
        fallback = self._reflect_rule(
            sample=sample,
            pred_report=pred_report,
            ref_report=ref_report,
            retrieved_rules=retrieved_rules,
            used_rule_ids=used_rule_ids,
            validator=validator,
        )
        model_name = self.cfg.model_name
        if not model_name:
            return fallback

        rule_brief = [
            {
                "rule_id": r.rule_id,
                "rule_type": r.rule_type,
                "subtype": r.subtype,
                "title": r.title,
                "conditions": r.conditions,
                "instruction": r.instruction.to_dict() if hasattr(r.instruction, "to_dict") else {
                    "do": r.instruction.do,
                    "dont": r.instruction.dont,
                    "template_hint": r.instruction.template_hint,
                },
            }
            for r in retrieved_rules
        ]

        prompt = (
            "You are the MACE EDA discrepancy distillation module for chest X-ray report generation.\n"
            "Return ONLY valid JSON with keys: cause, errors, violated_rule_ids, error_summary, fact_differences, failure_mechanisms, candidate_rules.\n"
            "cause must be one of: missing_rule, retrieval_miss, bad_rule, generation_noncompliance, no_major_error.\n"
            "candidate_rules must be a list of rule JSON objects compatible with the Clinical Codex schema.\n"
            "Do not include markdown."
        )
        user_payload = {
            "case_id": sample.case_id,
            "context": sample.context.to_dict(),
            "pred_report": pred_report,
            "ref_report": ref_report,
            "retrieved_rules": rule_brief,
            "used_rule_ids": used_rule_ids,
            "validator_flags": validator.flags,
            "validator_violated_rule_ids": validator.violated_rule_ids,
            "fallback_reflection": fallback.to_dict(),
        }
        req = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "stream": False,
        }
        try:
            response = self._call_api(req)
            return self._sanitize_response(sample.case_id, response, fallback)
        except Exception:
            return fallback

    def reflect(
        self,
        sample: CaseSample,
        pred_report: str,
        ref_report: str,
        retrieved_rules: List[Rule],
        used_rule_ids: List[str],
        validator: ValidationResult,
    ) -> ReflectionRecord:
        if self.cfg.mode == "api":
            return self._reflect_api(
                sample=sample,
                pred_report=pred_report,
                ref_report=ref_report,
                retrieved_rules=retrieved_rules,
                used_rule_ids=used_rule_ids,
                validator=validator,
            )
        return self._reflect_rule(
            sample=sample,
            pred_report=pred_report,
            ref_report=ref_report,
            retrieved_rules=retrieved_rules,
            used_rule_ids=used_rule_ids,
            validator=validator,
        )

    def reflect_from_codex(
        self,
        *,
        sample: CaseSample,
        pred_report: str,
        report_facts: List[Dict] | None = None,
        selected_rules: List[Rule],
        used_rule_ids: List[str],
        rule_bank_rules: List[Rule] | None = None,
        evidence_regions: List[EvidenceRegion] | None = None,
        region_observations: List[RegionObservation] | None = None,
        kg_paths: List[Dict[str, Any]] | None = None,
        kg_consistency: Dict[str, Any] | None = None,
        enable_region_aware: bool = False,
    ) -> Dict:
        def _with_route_meta(payload: Dict, route: str, api_error: str = "") -> Dict:
            payload["reflector_backend"] = "api" if route == "api_success" else "rule"
            payload["reflector_route"] = route
            payload["reflector_api_error"] = api_error
            return payload

        bank_rules = list(rule_bank_rules if rule_bank_rules is not None else selected_rules)

        phase1_err = None
        if self.cfg.mode == "api" and self.cfg.model_name:
            try:
                phase1 = self.reflect_phase1_profile(sample=sample, pred_report=pred_report)
                phase1_backend = "api"
                phase1_route = "phase1_api_success"
            except Exception as exc:
                profile_errors = _heuristic_profile_errors(pred_report, sample.ref_report)
                phase1 = {
                    "case_id": sample.case_id,
                    "errors": profile_errors,
                    "error_summary": _count_errors(profile_errors),
                    "notes": "phase1 heuristic fallback",
                }
                phase1_backend = "heuristic"
                phase1_route = "phase1_fallback"
                phase1_err = str(exc)
        else:
            profile_errors = _heuristic_profile_errors(pred_report, sample.ref_report)
            phase1 = {
                "case_id": sample.case_id,
                "errors": profile_errors,
                "error_summary": _count_errors(profile_errors),
                "notes": "phase1 heuristic fallback",
            }
            phase1_backend = "heuristic"
            phase1_route = "phase1_rule_mode"

        phase2_err = None
        if self.cfg.mode == "api" and self.cfg.model_name:
            try:
                phase2 = self.reflect_phase2_map_rules(
                    sample=sample,
                    pred_report=pred_report,
                    phase1_profile=phase1,
                    rule_bank_rules=bank_rules,
                )
                phase2_backend = "api"
                phase2_route = "phase2_api_success"
            except Exception as exc:
                phase2 = self._heuristic_map_rules_from_phase1(
                    case_id=sample.case_id,
                    phase1_profile=phase1,
                    rules=bank_rules,
                )
                phase2_backend = "heuristic"
                phase2_route = "phase2_fallback"
                phase2_err = str(exc)
        else:
            phase2 = self._heuristic_map_rules_from_phase1(
                case_id=sample.case_id,
                phase1_profile=phase1,
                rules=bank_rules,
            )
            phase2_backend = "heuristic"
            phase2_route = "phase2_rule_mode"

        payload = {
            "case_id": sample.case_id,
            "matched_rule_ids": phase2.get("matched_rule_ids", []),
            "violated_rule_ids": phase2.get("violated_rule_ids", []),
            "missing_rule_topics": phase2.get("missing_rule_topics", []),
            "error_summary": phase1.get("error_summary", {"omission": 0, "commission": 0, "laterality_mismatch": 0, "contradiction": 0}),
            "notes": _merge_notes(str(phase1.get("notes", "")), str(phase2.get("notes", ""))),
            "reflector_backend": f"{phase1_backend}+{phase2_backend}",
            "reflector_route": f"{phase1_route}+{phase2_route}",
            "reflector_api_error": " | ".join(x for x in [phase1_err, phase2_err] if x) or "",
        }
        kg_payload = _kg_rule_suggestions_from_paths(
            pred_report=pred_report,
            kg_paths=list(kg_paths or []),
            kg_consistency=dict(kg_consistency or {}),
        )
        if kg_payload.get("kg_rule_suggestions"):
            payload["kg_aware"] = kg_payload
            payload["missing_rule_topics"] = sorted(
                set(
                    [str(x).strip() for x in payload.get("missing_rule_topics", []) if str(x).strip()]
                    + [str(x).strip() for x in kg_payload.get("kg_rule_suggestions", []) if str(x).strip()]
                )
            )
        if enable_region_aware and evidence_regions:
            region_payload = self._reflect_region_aware(
                sample=sample,
                pred_report=pred_report,
                evidence_regions=list(evidence_regions or []),
                region_observations=list(region_observations or []),
            )
            payload["region_aware"] = region_payload
            extra_topics = [str(x).strip() for x in region_payload.get("region_rule_suggestions", []) if str(x).strip()]
            payload["missing_rule_topics"] = sorted(
                set([str(x).strip() for x in payload.get("missing_rule_topics", []) if str(x).strip()] + extra_topics)
            )
        return payload


