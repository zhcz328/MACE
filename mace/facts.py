from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


_FINDING_KW = {
    "pleural_effusion": ["pleural effusion", "effusion"],
    "pneumothorax": ["pneumothorax"],
    "cardiomegaly": ["cardiomegaly", "cardiomediastinal silhouette is mildly enlarged"],
    "consolidation": ["consolidation", "airspace opacity"],
}

_NEGATIONS = (" no ", " without ", " absent ", "negative for")
_UNCERTAIN = (" possible ", " may ", " cannot exclude ", " likely ", " suspicious ")


def _split_sections(report: str) -> Tuple[str, str]:
    text = " " + " ".join(report.replace("\n", " ").split()) + " "
    low = text.lower()
    f_idx = low.find("findings:")
    i_idx = low.find("impression:")
    findings = ""
    impression = ""
    if f_idx >= 0 and i_idx > f_idx:
        findings = text[f_idx + len("findings:") : i_idx].strip()
        impression = text[i_idx + len("impression:") :].strip()
    elif i_idx >= 0:
        impression = text[i_idx + len("impression:") :].strip()
    else:
        findings = text.strip()
    return findings, impression


def extract_report_facts(report: str) -> List[Dict[str, Any]]:
    findings, impression = _split_sections(report)
    facts: List[Dict[str, Any]] = []
    sections = [("findings", findings), ("impression", impression)]

    for section_name, section in sections:
        if not section:
            continue
        text = " " + section.lower() + " "
        for obs, kws in _FINDING_KW.items():
            if not any(kw in text for kw in kws):
                continue
            anatomy = "thorax"
            if " left " in text:
                anatomy = "left_" + obs
            elif " right " in text:
                anatomy = "right_" + obs
            assertion = "present"
            if any(n in text for n in _NEGATIONS):
                assertion = "absent"
            elif any(u in text for u in _UNCERTAIN):
                assertion = "uncertain"
            certainty = "high" if assertion != "uncertain" else "medium"
            facts.append(
                {
                    "anatomy": anatomy,
                    "observation": obs,
                    "assertion": assertion,
                    "certainty": certainty,
                    "source_section": section_name,
                }
            )
    return facts


def diff_report_facts(pred_facts: List[Dict[str, Any]], ref_facts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pred_idx = {(x.get("observation"), x.get("assertion")) for x in pred_facts}
    ref_idx = {(x.get("observation"), x.get("assertion")) for x in ref_facts}

    differences: List[Dict[str, Any]] = []
    for obs, assertion in sorted(ref_idx - pred_idx):
        diff_type = "clinical_mismatch" if assertion == "present" else "reporting_preference"
        differences.append(
            {
                "difference_type": diff_type,
                "fact_op": "omission",
                "observation": obs,
                "assertion": assertion,
                "impact": "high" if assertion == "present" else "medium",
            }
        )
    for obs, assertion in sorted(pred_idx - ref_idx):
        diff_type = "clinical_mismatch" if assertion == "present" else "reporting_preference"
        differences.append(
            {
                "difference_type": diff_type,
                "fact_op": "commission",
                "observation": obs,
                "assertion": assertion,
                "impact": "high" if assertion == "present" else "medium",
            }
        )
    if not differences:
        differences.append(
            {
                "difference_type": "reporting_preference",
                "fact_op": "none",
                "observation": "",
                "assertion": "",
                "impact": "low",
            }
        )
    return differences


def infer_failure_mechanisms(
    differences: List[Dict[str, Any]], finding_candidates: List[str]
) -> List[str]:
    mechanisms: List[str] = []
    candidate_set = set(finding_candidates)
    for row in differences:
        if row.get("difference_type") != "clinical_mismatch":
            continue
        obs = row.get("observation", "")
        op = row.get("fact_op", "")
        if op == "omission":
            if obs in candidate_set or any(x.startswith(obs + "_") for x in candidate_set):
                mechanisms.append(f"missed_supported_finding:{obs}")
            else:
                mechanisms.append(f"weak_visual_support_or_candidate_gap:{obs}")
        elif op == "commission":
            mechanisms.append(f"unsupported_generation_or_template_bias:{obs}")
    return sorted(set(mechanisms))
