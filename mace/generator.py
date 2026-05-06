from __future__ import annotations

import re
import time
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from mace.api_client import call_chat_completions
from mace.facts import extract_report_facts
from mace.schema import CaseSample, EvidenceRegion, GenerationTrace, RegionObservation, Rule
from mace.retriever import RetrievedRule
from mace.utils import image_path_to_data_url, parse_json_object

DEFAULT_GENERATOR_PROMPT = """You are a thoracic radiology assistant. Write one-line chest X-ray report in this exact format: Findings: ... Impression: ... Use the whole image as primary evidence. Do not add unsupported findings, diagnoses, recommendations, or follow-up advice. Keep concise and clinically standard.

{{CODEX_RULES}}"""

FINDING_GATE_RULES: Dict[str, Dict[str, Any]] = {
    "pleural_effusion": {
        "min_confidence": 0.9,
        "max_uncertainty": 0.2,
        "require_strength": "strong",
        "require_context_candidate": False,
        "allowed_anatomy_tags": {"left_cpa", "right_cpa", "left_lower_lung", "right_lower_lung"},
    },
    "pneumothorax": {
        "min_confidence": 0.94,
        "max_uncertainty": 0.15,
        "require_strength": "strong",
        "require_context_candidate": True,
        "allowed_anatomy_tags": {"left_upper_lung", "right_upper_lung", "left_lung", "right_lung"},
    },
    "cardiomegaly": {
        "min_confidence": 0.97,
        "max_uncertainty": 0.1,
        "require_strength": "strong",
        "require_context_candidate": True,
        "allowed_anatomy_tags": {"cardiac_silhouette", "mediastinum"},
    },
    "edema": {
        "min_confidence": 0.95,
        "max_uncertainty": 0.15,
        "require_strength": "strong",
        "require_context_candidate": True,
        "allowed_anatomy_tags": {"left_lung", "right_lung", "left_lower_lung", "right_lower_lung"},
    },
    "atelectasis": {
        "min_confidence": 0.95,
        "max_uncertainty": 0.15,
        "require_strength": "strong",
        "require_context_candidate": True,
        "allowed_anatomy_tags": {"left_lower_lung", "right_lower_lung", "left_lung", "right_lung"},
    },
    "opacity": {
        "min_confidence": 0.96,
        "max_uncertainty": 0.12,
        "require_strength": "strong",
        "require_context_candidate": True,
        "allowed_anatomy_tags": {"left_lower_lung", "right_lower_lung", "left_lung", "right_lung"},
    },
    "consolidation": {
        "min_confidence": 0.98,
        "max_uncertainty": 0.08,
        "require_strength": "strong",
        "require_context_candidate": True,
        "allowed_anatomy_tags": {"left_lower_lung", "right_lower_lung", "left_lung", "right_lung"},
    },
}

def _build_prompt(sample: CaseSample, retrieved: List[RetrievedRule]) -> str:
    ctx = sample.context
    lines: List[str] = []
    lines.append("You are a board-certified thoracic radiologist.")
    lines.append("Generate one chest X-ray report in one line: Findings: ... Impression: ...")
    lines.append("")
    lines.append("Structured context:")
    lines.append(f"- case_id: {sample.case_id}")
    lines.append(f"- view_position: {ctx.view_position}")
    lines.append(f"- visible_regions: {', '.join(ctx.visible_regions) if ctx.visible_regions else 'none'}")
    lines.append(
        f"- finding_candidates: {', '.join(ctx.finding_candidates) if ctx.finding_candidates else 'none'}"
    )
    lines.append(f"- quality_flags: {', '.join(ctx.quality_flags) if ctx.quality_flags else 'none'}")
    lines.append(f"- has_prior: {ctx.has_prior}")
    lines.append("")
    lines.append("Rules (must follow):")
    for idx, row in enumerate(retrieved, start=1):
        rule = row.rule
        do_block = "; ".join(rule.instruction.do) if rule.instruction.do else ""
        dont_block = "; ".join(rule.instruction.dont) if rule.instruction.dont else ""
        lines.append(f"{idx}. [{rule.rule_id}] {rule.title}")
        if do_block:
            lines.append(f"   DO: {do_block}")
        if dont_block:
            lines.append(f"   DONT: {dont_block}")
    lines.append("")
    lines.append("Hard constraints:")
    lines.append("- Do not claim comparison with prior study if has_prior is false.")
    lines.append("- Keep laterality consistent (left/right).")
    lines.append("- Do not add recommendations or follow-up advice.")
    lines.append("- Do not add broad normal checklists like ribs/clavicles intact, no fracture, no dislocation, or aortic arch normal unless directly relevant.")
    lines.append("- Do not add broad negative statements like no pneumonia, no interstitial lung disease, no pulmonary edema, or no pleural effusion unless the whole image directly supports them.")
    lines.append("- Do not translate enlarged cardiac silhouette into cardiomegaly unless the whole image clearly supports heart enlargement.")
    lines.append("- No markdown.")
    lines.append("- Single line only.")
    return "\n".join(lines)


def _rule_guidance_text(rule: Rule) -> str:
    hint = str(rule.instruction.template_hint or "").strip()
    if hint:
        return hint
    summary = str(getattr(rule.instruction, "summary", "") or "").strip()
    if summary:
        return summary
    for row in rule.instruction.do or []:
        text = str(row).strip()
        if text:
            return text
    return ""


def _rule_text_blob(rule: Rule) -> str:
    parts = [
        str(rule.rule_id),
        str(rule.title),
        str(rule.subtype),
        str(rule.instruction.template_hint or ""),
        " ".join(str(x) for x in (rule.instruction.do or [])),
        " ".join(str(x) for x in (rule.instruction.dont or [])),
    ]
    return " ".join(parts).lower()


def _is_shadow_rule(rule: Rule) -> bool:
    return str(getattr(rule, "status", "")).strip().lower() == "shadow"


def _topic_priority(rule: Rule) -> int:
    text = _rule_text_blob(rule)
    if any(x in text for x in ("laterality", "left", "right", "location inconsistency")):
        return 100
    if any(x in text for x in ("definitive normal", "no acute cardiopulmonary abnormality", "supported abnormality")):
        return 95
    if any(x in text for x in ("device", "tube", "line", "picc", "enteric", "catheter")):
        return 90
    if any(x in text for x in ("pleural", "effusion", "pneumothorax")):
        return 80
    if any(x in text for x in ("interval", "unchanged", "improved", "resolved", "new")):
        return 78
    if any(x in text for x in ("severity", "mild", "moderate", "severe", "extent")):
        return 74
    if any(x in text for x in ("postoperative", "postsurgical", "sternotomy", "chronic")):
        return 72
    return 60


def _collect_prompt_codex_rules(rules: List[Rule]) -> List[Rule]:
    seen: set[str] = set()
    out: List[Rule] = []
    for rule in (rules or []):
        if not isinstance(rule, Rule):
            continue
        rid = str(getattr(rule, "rule_id", "") or "").strip()
        if not rid:
            continue
        if rid in seen:
            continue
        seen.add(rid)
        out.append(rule)
    return out


def _render_codex_rules_block(rules: List[Rule]) -> str:
    rendered: List[str] = []
    seen_text: set[str] = set()
    for rule in _collect_prompt_codex_rules(rules):
        text = _rule_guidance_text(rule)
        if not text:
            text = str(getattr(rule, "title", "") or getattr(rule, "rule_id", "")).strip()
        text = " ".join(str(text).split()).strip()
        if not text:
            continue
        key = text.lower()
        if key in seen_text:
            continue
        seen_text.add(key)
        rendered.append(f"- {text}")
    if not rendered:
        rendered = ["- none"]
    return "Clinical Codex Rules\n" + "\n".join(rendered)


def _prompt_rule_lines(rules: List[Rule]) -> str:
    # Backward-compatible shim for old call sites.
    return _render_codex_rules_block(rules)


def _build_prompt_codex(sample: CaseSample, rules: List[Rule]) -> str:
    return _merge_prompt_with_codex_rules("", rules, sample=sample)


def build_fixed_region_bbox_prior(evidence_regions: List[EvidenceRegion]) -> Dict[str, Any]:
    target_region_aliases: Dict[str, List[str]] = {
        "left_apex": ["left_apex", "left_apical_zone", "left_upper_lung"],
        "right_apex": ["right_apex", "right_apical_zone", "right_upper_lung"],
        "left_upper_lung": ["left_upper_lung", "left_upper_lung_zone"],
        "right_upper_lung": ["right_upper_lung", "right_upper_lung_zone"],
        "left_lower_lung": ["left_lower_lung", "left_lower_lung_zone"],
        "right_lower_lung": ["right_lower_lung", "right_lower_lung_zone"],
        "left_cpa": ["left_cpa", "left_costophrenic_angle"],
        "right_cpa": ["right_cpa", "right_costophrenic_angle"],
    }
    ranked = sorted(
        [x for x in (evidence_regions or []) if isinstance(x, EvidenceRegion)],
        key=lambda r: (float(r.priority), float(r.score)),
        reverse=True,
    )
    best_by_target: Dict[str, EvidenceRegion] = {}
    for row in ranked:
        tag = str(row.anatomical_tag or "").strip().lower()
        if not tag:
            continue
        for target_name, aliases in target_region_aliases.items():
            if target_name in best_by_target:
                continue
            if tag in set(a.lower() for a in aliases):
                best_by_target[target_name] = row
                break

    ordered_targets = [
        "left_apex",
        "right_apex",
        "left_upper_lung",
        "right_upper_lung",
        "left_lower_lung",
        "right_lower_lung",
        "left_cpa",
        "right_cpa",
    ]
    regions_used: List[str] = []
    parts: List[str] = []
    for target in ordered_targets:
        row = best_by_target.get(target)
        if row is None:
            continue
        bbox = list(row.bbox or [])[:4]
        if len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        regions_used.append(target)
        parts.append(f"{target}=({x1},{y1},{x2},{y2})")

    if parts:
        text = "Use these approximate region boxes as spatial priors if helpful: " + "; ".join(parts) + "."
    else:
        text = ""
    return {
        "bbox_prior_text": text,
        "regions_used": regions_used,
        "region_count": int(len(regions_used)),
    }


REGION_PROMPT_ORDER: List[str] = [
    "left_apex",
    "right_apex",
    "left_lung",
    "right_lung",
    "left_cpa",
    "right_cpa",
    "mediastinum",
    "cardiac_silhouette",
    "support_devices",
    "global",
]


def _normalize_prompt_region_name(name: str) -> str:
    n = str(name or "").strip().lower()
    alias_map: Dict[str, str] = {
        "left_upper_lung": "left_lung",
        "left_lower_lung": "left_lung",
        "right_upper_lung": "right_lung",
        "right_lower_lung": "right_lung",
        "left_costophrenic_angle": "left_cpa",
        "right_costophrenic_angle": "right_cpa",
        "left_apical_zone": "left_apex",
        "right_apical_zone": "right_apex",
        "left_lung_apex": "left_apex",
        "right_lung_apex": "right_apex",
    }
    if n in REGION_PROMPT_ORDER:
        return n
    return alias_map.get(n, n)


def map_evidence_regions_to_bbox_dict(evidence_regions: List[EvidenceRegion]) -> Dict[str, Tuple[int, int, int, int]]:
    alias_by_target: Dict[str, List[str]] = {
        "left_apex": ["left_apex", "left_apical_zone", "left_lung_apex", "left_upper_lung"],
        "right_apex": ["right_apex", "right_apical_zone", "right_lung_apex", "right_upper_lung"],
        "left_lung": ["left_lung", "left_upper_lung", "left_lower_lung", "left_upper_lung_zone", "left_lower_lung_zone"],
        "right_lung": ["right_lung", "right_upper_lung", "right_lower_lung", "right_upper_lung_zone", "right_lower_lung_zone"],
        "left_cpa": ["left_cpa", "left_costophrenic_angle", "left_costophrenic"],
        "right_cpa": ["right_cpa", "right_costophrenic_angle", "right_costophrenic"],
        "mediastinum": ["mediastinum", "hilar", "hilum"],
        "cardiac_silhouette": ["cardiac_silhouette", "heart", "cardiac", "cardiomediastinal"],
        "support_devices": ["support_devices", "device", "tube", "line", "catheter"],
        "global": [],
    }
    ranked = sorted(
        [x for x in (evidence_regions or []) if isinstance(x, EvidenceRegion)],
        key=lambda r: (float(r.priority), float(r.score)),
        reverse=True,
    )
    out: Dict[str, Tuple[int, int, int, int]] = {}
    for row in ranked:
        tag = str(row.anatomical_tag or "").strip().lower()
        if not tag:
            continue
        bbox = list(row.bbox or [])[:4]
        if len(bbox) != 4:
            continue
        try:
            bbox_t = tuple(int(round(float(v))) for v in bbox)
        except Exception:
            continue
        for target in REGION_PROMPT_ORDER:
            if target in out:
                continue
            aliases = alias_by_target.get(target, [])
            if tag in aliases:
                out[target] = bbox_t
                break
    return out


# LEGACY:
# This helper maps rules into region buckets for old region-specific rule rendering.
# The current generator main path renders only Region Bounding Boxes in region block.
# Do not reconnect this routing into the main prompt path without re-auditing.
def _rule_region_bucket(rule: Rule) -> str:
    fields: List[str] = [
        str(getattr(rule, "region_family", "") or ""),
        str(rule.subtype or ""),
        str(rule.title or ""),
        str(rule.instruction.template_hint or ""),
        " ".join([str(x) for x in (rule.instruction.do or [])]),
        " ".join([str(x) for x in (rule.instruction.dont or [])]),
    ]
    scope = rule.scope if isinstance(rule.scope, dict) else {}
    cond = rule.conditions if isinstance(rule.conditions, dict) else {}
    fields.append(json.dumps(scope, ensure_ascii=False) if scope else "")
    fields.append(json.dumps(cond, ensure_ascii=False) if cond else "")
    text = " ".join(fields).lower()

    def _has_any(keys: Tuple[str, ...]) -> bool:
        return any(k in text for k in keys)

    if _has_any(("left apex", "left_apex", "left apical", "left_lung_apex")):
        return "left_apex"
    if _has_any(("right apex", "right_apex", "right apical", "right_lung_apex")):
        return "right_apex"
    if _has_any(("left cpa", "left_cpa", "left costophrenic", "left pleural angle")):
        return "left_cpa"
    if _has_any(("right cpa", "right_cpa", "right costophrenic", "right pleural angle")):
        return "right_cpa"
    if _has_any(("mediastinum", "hilar", "hilum")):
        return "mediastinum"
    if _has_any(("cardiac silhouette", "cardiac_silhouette", "cardiomediastinal", "heart size", "heart")):
        return "cardiac_silhouette"
    if _has_any(("support device", "device", "tube", "line", "et tube", "ett", "picc", "catheter", "lead", "pacer")):
        return "support_devices"
    if _has_any(
        (
            "left lung",
            "left_lower_lung",
            "left_upper_lung",
            "left upper lung",
            "left lower lung",
            "left basilar",
            "left base",
            "left retrocardiac",
        )
    ):
        return "left_lung"
    if _has_any(
        (
            "right lung",
            "right_lower_lung",
            "right_upper_lung",
            "right upper lung",
            "right lower lung",
            "right basilar",
            "right base",
        )
    ):
        return "right_lung"
    return "global"


# LEGACY:
# This helper supports old region-specific rule rendering by bucket.
# The current generator main path does not inject per-region rule text.
def group_rules_by_region(selected_rules: List[Rule]) -> Dict[str, List[Rule]]:
    grouped: Dict[str, List[Rule]] = {k: [] for k in REGION_PROMPT_ORDER}
    for rule in selected_rules or []:
        if not isinstance(rule, Rule):
            continue
        bucket = _normalize_prompt_region_name(_rule_region_bucket(rule))
        if bucket not in grouped:
            bucket = "global"
        grouped[bucket].append(rule)
    for k in grouped:
        grouped[k] = list({str(r.rule_id): r for r in grouped[k]}.values())
    return grouped


# LEGACY:
# Old region-rule prioritization helper kept for compatibility only.
def _is_priority_region_rule(rule: Rule) -> bool:
    if not isinstance(rule, Rule):
        return False
    return bool(getattr(rule, "needs_strengthening", False)) or int(
        getattr(rule, "noncompliance_count", 0) or 0
    ) > 0


# LEGACY:
# Old region-rule prioritization helper kept for compatibility only.
def _sort_priority_region_rules(rules: List[Rule]) -> List[Rule]:
    return sorted(
        list(rules or []),
        key=lambda r: (
            -int(getattr(r, "noncompliance_count", 0) or 0),
            -float(getattr(r, "priority", 0.0) or 0.0),
            str(getattr(r, "rule_id", "") or ""),
        ),
    )


def build_region_organized_prompt_block(
    *,
    selected_rules: List[Rule],
    evidence_regions: List[EvidenceRegion],
    max_priority_rules_per_region: int = 1,
) -> Dict[str, Any]:
    bbox_map = map_evidence_regions_to_bbox_dict(evidence_regions or [])
    lines: List[str] = ["Region Bounding Boxes"]
    for region in REGION_PROMPT_ORDER:
        if region == "global":
            continue
        bbox = bbox_map.get(region)
        if bbox is None:
            continue
        lines.append(f"- {region}: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]")
    if len(lines) == 1:
        lines.append("- none")
    block = "\n".join(lines)
    return {
        "region_codex_prompt": block,
        "region_bbox_map": {k: list(v) for k, v in bbox_map.items()},
    }

def _build_evidence_region_lines(
    evidence_regions: List[EvidenceRegion],
    region_observations: List[RegionObservation],
) -> str:
    region_lines: List[str] = []
    obs_by_id = {o.region_id: o for o in region_observations}
    for idx, reg in enumerate(evidence_regions, start=1):
        obs = obs_by_id.get(reg.region_id)
        obs_text = obs.observation if obs else ""
        suspected = ", ".join(obs.suspected_findings) if obs and obs.suspected_findings else "none"
        negatives = ", ".join(obs.negative_findings) if obs and obs.negative_findings else "none"
        conf = f"{(obs.confidence if obs else reg.score):.2f}"
        region_lines.append(
            f"{idx}. [{reg.region_id}] tag={reg.anatomical_tag} score={reg.score:.2f} priority={reg.priority:.2f} "
            f"obs_conf={conf} observation={obs_text} suspected={suspected} negatives={negatives}"
        )
    return "\n".join(region_lines) if region_lines else "- none"


def _primary_region_signal(obs: RegionObservation | None) -> str:
    if obs is None:
        return "none_detected"
    suspected = [str(x).strip() for x in (obs.suspected_findings or []) if str(x).strip()]
    if suspected:
        return ", ".join(suspected[:2])
    negatives = [str(x).strip() for x in (obs.negative_findings or []) if str(x).strip()]
    if negatives and not obs.supports_normality:
        return ", ".join(negatives[:1])
    return "none_detected"


def _looks_abnormal_text(text: str) -> bool:
    t = str(text or "").lower()
    if not t:
        return False
    keywords = (
        "opacity",
        "consolid",
        "effusion",
        "pneumothorax",
        "atelect",
        "edema",
        "infiltrat",
        "cardiomegaly",
        "fracture",
        "enlarg",
        "mass",
        "nodule",
        "lesion",
        "airspace",
    )
    return any(k in t for k in keywords)


def _sanitize_observation_text(obs_text: str, *, conf: float, has_supported_signal: bool) -> str:
    txt = str(obs_text or "").strip()
    if not txt:
        return ""
    if not has_supported_signal:
        return ""
    low = txt.lower()
    banned_surface_terms = (
        "infiltrate",
        "infiltrates",
        "consolidation",
        "pneumonia",
        "interstitial",
        "chronic",
        "copd",
        "cardiomegaly",
        "edema",
        "effusion",
        "pneumothorax",
        "atelectasis",
        "recommend",
        "recommended",
        "recommendation",
    )
    if any(term in low for term in banned_surface_terms):
        return ""
    # Guard against low-confidence hallucination-prone terms.
    risky = ("mass", "nodule", "fracture", "dislocation", "lesion", "tumor")
    low_conf = float(conf) < 0.8
    if low_conf and (not has_supported_signal):
        if any(k in low for k in risky):
            return ""
    return txt
def _clean_observation_text(text: str) -> str:
    return " ".join(str(text or "").split()).strip()


def _observation_gate(sample: CaseSample, reg: EvidenceRegion, obs: RegionObservation | None) -> tuple[str, List[str]]:
    _ = sample
    reasons: List[str] = []
    raw = _clean_observation_text(obs.observation if obs is not None else "")
    conf = float(obs.confidence) if obs is not None else float(reg.score)
    uncertainty = float(obs.uncertainty) if obs is not None else max(0.0, 1.0 - conf)
    strength = str(obs.evidence_strength if obs is not None else "").strip().lower()
    low = raw.lower()

    if not raw:
        reasons.append("empty_observation")
        return "", reasons
    anatomy = str(reg.anatomical_tag or "").strip().lower()
    if anatomy in {"cardiac_silhouette", "mediastinum"}:
        reasons.append("anatomy_blocked_for_observation_injection")
        return "", reasons
    blocked_terms = []
    if obs is not None and isinstance(obs.debug_info, dict):
        blocked_terms = [str(x).strip().lower() for x in obs.debug_info.get("blocked_terms", []) if str(x).strip()]
    if blocked_terms:
        reasons.append("blocked_high_risk_terms_present")
        return "", reasons

    hard_banned = ("mass", "fracture", "dislocation", "tumor", "lesion", "nodule", "pneumonia")
    soft_banned = (
        "infiltrate",
        "infiltrates",
        "consolidation",
        "interstitial",
        "copd",
        "chronic",
        "recommend",
        "cardiomegaly",
        "edema",
        "effusion",
        "pneumothorax",
        "atelectasis",
    )
    if any(x in low for x in hard_banned):
        reasons.append("observation_contains_banned_term")
        return "", reasons
    if any(x in low for x in soft_banned):
        reasons.append("observation_contains_semi_diagnostic_term")
        return "", reasons

    if conf < 0.88:
        reasons.append(f"confidence_below_threshold:{conf:.2f}<0.88")
    if uncertainty > 0.35:
        reasons.append(f"uncertainty_above_threshold:{uncertainty:.2f}>0.35")
    if strength not in {"moderate", "strong"}:
        reasons.append(f"strength_too_weak:{strength or 'none'}")

    descriptive_keywords = (
        "opacity",
        "hazy",
        "patchy",
        "blunting",
        "lucency",
        "linear",
        "fluid-like",
        "pleural blunting",
    )
    if not any(k in low for k in descriptive_keywords):
        reasons.append("not_descriptive_enough")

    if reasons:
        return "", reasons
    return raw, []


def _build_region_debug_entry(
    sample: CaseSample,
    reg: EvidenceRegion,
    obs: RegionObservation | None,
    *,
    has_any_positive: bool,
    final_prompt_line: str,
) -> Dict[str, Any]:
    obs = obs or RegionObservation(
        region_id=reg.region_id,
        anatomical_tag=reg.anatomical_tag,
        observation="",
        suspected_findings=[],
        negative_findings=[],
        confidence=float(reg.score),
        supports_normality=False,
        raw_model_output="",
    )
    debug_info = obs.debug_info if isinstance(obs.debug_info, dict) else {}
    blocked_terms = [str(x).strip() for x in debug_info.get("blocked_terms", []) if str(x).strip()]
    allowed_observation, rejected_reasons = _observation_gate(sample, reg, obs)
    positive_signal = bool(allowed_observation)
    if positive_signal:
        trigger_rule = "observation_weak_evidence_allowed"
    elif has_any_positive:
        trigger_rule = "context_only_anchor_due_to_other_abnormal_region"
    else:
        trigger_rule = "no_allowed_observation"
    return {
        "region_id": reg.region_id,
        "anatomical_tag": reg.anatomical_tag,
        "laterality": obs.laterality_cue or reg.laterality or "unspecified",
        "location_cue": obs.location_cue or reg.anatomical_tag,
        "confidence": float(obs.confidence),
        "uncertainty": float(obs.uncertainty),
        "evidence_strength": str(obs.evidence_strength or ""),
        "supports_normality": bool(obs.supports_normality),
        "trigger_rule": trigger_rule,
        "injected_as_abnormal": bool(positive_signal),
        "allowed_observation": allowed_observation,
        "observation_rejected_reasons": rejected_reasons,
        "filtered_terms": blocked_terms,
        "raw_observation": str(debug_info.get("raw_observation", obs.observation or "")),
        "final_observation": str(obs.observation or ""),
        "final_prompt_fragment": final_prompt_line,
    }


def _select_informative_evidence(
    sample: CaseSample,
    evidence_regions: List[EvidenceRegion],
    region_observations: List[RegionObservation],
    *,
    max_regions: int = 2,
    apply_observation_gate: bool = True,
) -> tuple[List[EvidenceRegion], List[RegionObservation]]:
    """
    Keep prompt evidence focused:
    - prefer abnormal/suspected regions;
    - keep only a small number of negative-only support regions;
    - avoid flooding generator with neutral/no-finding region lines.
    """
    obs_by_id = {o.region_id: o for o in region_observations}
    pos: List[tuple[float, EvidenceRegion]] = []

    for reg in evidence_regions:
        obs = obs_by_id.get(reg.region_id)
        conf = float(obs.confidence) if obs is not None else float(reg.score)
        pri = float(reg.priority)
        if bool(apply_observation_gate):
            allowed_observation, _ = _observation_gate(sample, reg, obs)
            is_pos = bool(allowed_observation)
        else:
            is_pos = bool(str(obs.observation if obs is not None else "").strip())

        # stable score: confidence first, then detector priority
        anatomy = str(reg.anatomical_tag or "").strip().lower()
        anatomy_bonus = 0.0
        if anatomy in {"left_cpa", "right_cpa"}:
            anatomy_bonus = 200.0
        elif anatomy in {"left_lower_lung", "right_lower_lung"}:
            anatomy_bonus = 100.0
        rank = conf * 1000.0 + anatomy_bonus + pri
        if is_pos:
            pos.append((rank, reg))

    pos.sort(key=lambda x: x[0], reverse=True)

    chosen: List[EvidenceRegion] = []
    max_regions = max(1, int(max_regions))

    if pos:
        chosen.extend([r for _, r in pos[: min(len(pos), max_regions)]])

    # Preserve original order in final prompt for readability.
    chosen_ids = {r.region_id for r in chosen}
    chosen_regions = [r for r in evidence_regions if r.region_id in chosen_ids]
    chosen_obs = [o for o in region_observations if o.region_id in chosen_ids]
    return chosen_regions, chosen_obs


def _build_structured_evidence_lines(
    sample: CaseSample,
    evidence_regions: List[EvidenceRegion],
    region_observations: List[RegionObservation],
    *,
    limit: int = 8,
    apply_observation_gate: bool = True,
) -> tuple[str, List[Dict[str, Any]]]:
    obs_by_id = {o.region_id: o for o in region_observations}
    debug_rows: List[Dict[str, Any]] = []
    lines: List[str] = []
    for idx, reg in enumerate(evidence_regions[: max(0, int(limit))], start=1):
        obs = obs_by_id.get(reg.region_id)
        lat = str((obs.laterality_cue if obs else "") or (reg.laterality or "") or "").strip() or "unspecified"
        loc = str((obs.location_cue if obs else "") or reg.anatomical_tag or "").strip() or "unspecified"
        conf = float(obs.confidence) if obs is not None else float(reg.score)
        if bool(apply_observation_gate):
            obs_text, rejected_reasons = _observation_gate(sample, reg, obs)
            obs_text = _sanitize_observation_text(obs_text, conf=conf, has_supported_signal=bool(obs_text))
        else:
            obs_text = str(obs.observation if obs is not None else "").strip()
            rejected_reasons = []
        if not obs_text:
            continue
        _ = [float(x) for x in (reg.bbox or [0, 0, 0, 0])[:4]]
        line = f"- {idx}. observation={obs_text}; part={loc}; laterality={lat}; confidence={conf:.2f}."
        lines.append(line)
        debug_rows.append(
            _build_region_debug_entry(
                sample,
                reg,
                obs,
                has_any_positive=True,
                final_prompt_line=line,
            )
        )
        if rejected_reasons:
            debug_rows[-1]["observation_rejected_reasons"] = rejected_reasons
    return ("\n".join(lines) if lines else "- none"), debug_rows


def _build_full_evidence_debug(
    sample: CaseSample,
    evidence_regions: List[EvidenceRegion],
    region_observations: List[RegionObservation],
    *,
    apply_observation_gate: bool = True,
) -> List[Dict[str, Any]]:
    obs_by_id = {o.region_id: o for o in region_observations}
    rows: List[Dict[str, Any]] = []
    for reg in evidence_regions:
        obs = obs_by_id.get(reg.region_id)
        lat = str((obs.laterality_cue if obs else "") or (reg.laterality or "") or "").strip() or "unspecified"
        loc = str((obs.location_cue if obs else "") or reg.anatomical_tag or "").strip() or "unspecified"
        conf = float(obs.confidence) if obs is not None else float(reg.score)
        if bool(apply_observation_gate):
            obs_text, _ = _observation_gate(sample, reg, obs)
            obs_text = _sanitize_observation_text(obs_text, conf=conf, has_supported_signal=bool(obs_text))
        else:
            obs_text = str(obs.observation if obs is not None else "").strip()
        prompt_line = ""
        if obs_text:
            prompt_line = f"observation={obs_text}; part={loc}; laterality={lat}; confidence={conf:.2f}."
        rows.append(
            _build_region_debug_entry(
                sample,
                reg,
                obs,
                has_any_positive=bool(obs_text),
                final_prompt_line=prompt_line,
            )
        )
    return rows


def _derive_evidence_support(region_observations: List[RegionObservation]) -> Dict[str, bool]:
    support = {
        "opacity_like": False,
        "pleural_blunting": False,
        "linear_opacity": False,
    }
    for obs in region_observations:
        txt = str(obs.observation or "").lower()
        if not txt:
            continue
        if any(k in txt for k in ("hazy opacity", "patchy opacity", "linear opacity")):
            support["opacity_like"] = True
        if "linear opacity" in txt:
            support["linear_opacity"] = True
        if "pleural blunting" in txt:
            support["pleural_blunting"] = True
    return support


def _remove_sentences_with_terms(report: str, terms: List[str]) -> tuple[str, List[str]]:
    text = str(report or "").strip()
    if not text:
        return "", []
    # Keep simple sentence-ish chunks; report is expected to be one line.
    chunks = [c.strip() for c in text.replace(";", ". ").split(". ") if c.strip()]
    kept: List[str] = []
    removed_terms: List[str] = []
    for c in chunks:
        low = c.lower()
        hit = [t for t in terms if t in low]
        if hit:
            removed_terms.extend(hit)
            continue
        kept.append(c)
    if not kept:
        return text, sorted(set(removed_terms))
    out = ". ".join(kept).strip()
    if out and not out.endswith("."):
        out += "."
    return out, sorted(set(removed_terms))


def _apply_evidence_posthoc_guard(report: str, region_observations: List[RegionObservation]) -> tuple[str, Dict[str, Any]]:
    """
    Conservative post-hoc guard:
    - do not add any new findings;
    - only remove high-risk unsupported diagnostic claims.
    """
    support = _derive_evidence_support(region_observations)
    block_terms: List[str] = ["cardiomegaly", "consolidation", "pneumonia", "pneumothorax"]
    if not support.get("pleural_blunting", False):
        block_terms.extend(["pleural effusion", "effusion"])
    if not support.get("opacity_like", False):
        block_terms.extend(["edema", "atelectasis"])
    filtered, removed = _remove_sentences_with_terms(report, block_terms)
    debug = {
        "mode": "posthoc_delete_only",
        "support": support,
        "blocked_terms": sorted(set(block_terms)),
        "removed_terms": removed,
        "changed": filtered != str(report or "").strip(),
    }
    return filtered, debug


def _merge_prompt_with_codex_rules(
    base_prompt: str,
    rules: List[Rule],
    *,
    sample: CaseSample | None = None,
    core_limit: int = 5,
    case_limit: int = 5,
    advisory_limit: int = 2,
) -> str:
    """
    Merge user prompt override with codex guidance.
    - If prompt contains {{CODEX_RULES}}, replace it with rule lines.
    - Otherwise append a compact codex block to keep behavior predictable.
    """
    prompt = str(base_prompt or "").strip()
    if not prompt:
        prompt = DEFAULT_GENERATOR_PROMPT
    if not prompt:
        prompt = DEFAULT_GENERATOR_PROMPT

    rule_lines = _render_codex_rules_block(rules)
    marker = "{{CODEX_RULES}}"
    if marker in prompt:
        return prompt.replace(marker, rule_lines)

    extra = f"\n\n{rule_lines}\nDo not force unsupported findings."
    return prompt + extra


def _append_regional_attention_prior(prompt: str) -> str:
    prior = (
        "Regional Attention Prior\n"
        "Use the provided region bounding boxes as spatial attention hints.\n"
        "Do not assume every region contains an abnormality.\n"
        "Use only image-supported findings."
    )
    return prompt + "\n\n" + prior


def _append_prompt_closing_line(prompt: str) -> str:
    return prompt + "\n\nWrite a concise chest X-ray report using only supported observations."


def _split_report_sections(text: str) -> tuple[str, str]:
    raw = " ".join(str(text or "").replace("\n", " ").split()).strip()
    if not raw:
        return "", ""
    low = raw.lower()
    f_idx = low.find("findings:")
    i_idx = low.find("impression:")
    findings = ""
    impression = ""
    if f_idx >= 0 and i_idx >= 0:
        if f_idx < i_idx:
            findings = raw[f_idx + len("findings:") : i_idx].strip()
            impression = raw[i_idx + len("impression:") :].strip()
        else:
            impression = raw[i_idx + len("impression:") : f_idx].strip()
            findings = raw[f_idx + len("findings:") :].strip()
    elif f_idx >= 0:
        findings = raw[f_idx + len("findings:") :].strip()
    elif i_idx >= 0:
        impression = raw[i_idx + len("impression:") :].strip()
    else:
        findings = raw
    return findings, impression


def _split_sentences_loose(text: str) -> List[str]:
    raw = " ".join(str(text or "").replace("\n", " ").split()).strip()
    if not raw:
        return []
    raw = raw.replace(";", ". ")
    parts = re.split(r"(?<=[.!?])\s+", raw)
    out: List[str] = []
    for part in parts:
        s = " ".join(str(part or "").split()).strip()
        if not s:
            continue
        if s[-1] not in ".!?":
            s += "."
        out.append(s)
    return out


def _dedupe_sentences(sentences: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for sent in sentences:
        norm = re.sub(r"[^a-z0-9]+", " ", str(sent or "").lower()).strip()
        if not norm:
            continue
        if norm in seen:
            continue
        seen.add(norm)
        out.append(sent)
    return out


def _normalize_sentence(sent: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(sent or "").lower()).strip()


def _is_meta_report_sentence(sent: str) -> bool:
    norm = _normalize_sentence(sent)
    if not norm:
        return True
    blocked_phrases = (
        "support device and tube findings are present",
        "support device and tube findings are",
        "device tube detail is present",
        "device tube findings are present",
        "findings are present",
        "detail is present",
        "preserve supported",
        "preserve device",
        "keep laterality consistent",
        "use the whole image",
        "primary evidence",
    )
    return any(phrase in norm for phrase in blocked_phrases)


def _is_generic_sentence(sent: str) -> bool:
    norm = _normalize_sentence(sent)
    generic_prefixes = (
        "heart size is normal",
        "mediastinal contours are normal",
        "mediastinum is unremarkable",
        "lungs are clear",
        "pleural spaces are clear",
        "costophrenic angles are sharp",
        "costophrenic angles are clear",
        "no pleural effusion",
        "no pneumothorax",
        "no focal consolidation",
        "no acute bony abnormality",
        "no evidence of acute osseous abnormality",
        "no acute osseous abnormality",
        "no pneumomediastinum",
        "no pneumoperitoneum",
    )
    return any(norm.startswith(prefix) for prefix in generic_prefixes)


def _sanitize_sentence_list(
    sentences: List[str],
    *,
    max_sentences: int,
    drop_generic: bool = False,
) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for sent in sentences:
        norm = _normalize_sentence(sent)
        if not norm:
            continue
        if _is_meta_report_sentence(sent):
            continue
        if drop_generic and _is_generic_sentence(sent):
            continue
        if norm in seen:
            continue
        seen.add(norm)
        out.append(sent)
        if len(out) >= max_sentences:
            break
    return out


def _build_impression_from_findings(findings_sents: List[str]) -> List[str]:
    salient = _sanitize_sentence_list(findings_sents, max_sentences=2, drop_generic=True)
    if salient:
        return salient
    fallback = _sanitize_sentence_list(findings_sents, max_sentences=2, drop_generic=False)
    return fallback


def _sanitize_generated_report(report: str) -> str:
    findings, impression = _split_report_sections(report)
    if not findings and not impression:
        return ""
    findings_sents = _dedupe_sentences(_split_sentences_loose(findings))
    impression_sents = _dedupe_sentences(_split_sentences_loose(impression))

    if not findings_sents and findings:
        findings_sents = [findings.strip()]
    if not impression_sents and impression:
        impression_sents = [impression.strip()]

    findings_sents = _sanitize_sentence_list(findings_sents, max_sentences=8, drop_generic=False)
    impression_sents = _sanitize_sentence_list(impression_sents, max_sentences=3, drop_generic=False)

    if not impression_sents or impression_sents == findings_sents:
        impression_sents = _build_impression_from_findings(findings_sents)

    if not findings_sents and impression_sents:
        findings_sents = impression_sents[:]

    findings_txt = " ".join(findings_sents).strip()
    impression_txt = " ".join(impression_sents).strip()
    if findings_txt and findings_txt[-1] not in ".!?":
        findings_txt += "."
    if impression_txt and impression_txt[-1] not in ".!?":
        impression_txt += "."

    if findings_txt and impression_txt:
        return f"Findings: {findings_txt} Impression: {impression_txt}"
    if findings_txt:
        return f"Findings: {findings_txt}"
    return f"Impression: {impression_txt}"


def _heuristic_report(sample: CaseSample) -> str:
    """Offline fallback generator for dry run and unit tests."""
    candidates = set(sample.context.finding_candidates)
    parts = []
    impr = []

    if "pleural_effusion_left" in candidates:
        parts.append("Small left pleural effusion.")
        impr.append("Small left pleural effusion.")
    if "pleural_effusion_right" in candidates:
        parts.append("Small right pleural effusion.")
        impr.append("Small right pleural effusion.")
    if "cardiomegaly" in candidates:
        parts.append("Cardiomediastinal silhouette is mildly enlarged.")
        impr.append("Mild cardiomegaly.")
    if "pneumothorax" in candidates:
        parts.append("Right pneumothorax is present.")
        impr.append("Right pneumothorax.")

    if not parts:
        parts.append("No focal consolidation, pleural effusion, or pneumothorax.")
        impr.append("No acute cardiopulmonary abnormality.")

    findings = " ".join(parts)
    impression = " ".join(impr[:2])
    return f"Findings: {findings} Impression: {impression}"


@dataclass
class APIGeneratorConfig:
    api_base: str = ""
    api_key: str = ""
    model_name: str = "gpt-4o-mini"
    timeout: int = 300
    retries: int = 2
    temperature: float = 0.2
    max_tokens: int = 220
    mode: str = "heuristic"  # heuristic | api
    prompt_override: str = ""
    include_support_image: bool = True
    evidence_prompt_style: str = "compact"  # compact | verbose
    enable_evidence_posthoc_guard: bool = True
    enable_evidence_observation_gate: bool = True
    enable_evidence_prompt_injection: bool = False
    evidence_prompt_max_lines: int = 6
    core_rule_limit: int = 5
    case_specific_rule_limit: int = 5
    advisory_shadow_rule_limit: int = 2
    rule_state_path: str = ""
    detector_tool_max_calls: int = 1
    fixed_region_prior_prompt: bool = False
    region_organized_prompt: bool = False
    fail_on_api_error: bool = False
    debug_api_text: bool = False
    fixed_region_prior_text: str = (
        "The bounding boxes below indicate corresponding anatomical regions to inspect. "
        "Use them as spatial cues only, not as proof of abnormality. "
        "Generate findings strictly from image-supported evidence and do not speculate."
    )


class ReportGenerator:
    def __init__(self, cfg: APIGeneratorConfig):
        self.cfg = cfg
        self._rule_state_by_id: Dict[str, Dict[str, Any]] = {}
        rs_path = str(getattr(cfg, "rule_state_path", "") or "").strip()
        if rs_path:
            try:
                p = Path(rs_path)
                if p.exists():
                    obj = json.loads(p.read_text(encoding="utf-8"))
                    rules = obj.get("rules", {}) if isinstance(obj, dict) else {}
                    if isinstance(rules, dict):
                        self._rule_state_by_id = {
                            str(k): v for k, v in rules.items() if isinstance(v, dict)
                        }
            except Exception:
                self._rule_state_by_id = {}

    def _allow_support_image(self) -> bool:
        return bool(self.cfg.include_support_image)

    @staticmethod
    def list_available_regions(evidence_regions: List[EvidenceRegion]) -> List[str]:
        tags: List[str] = []
        seen = set()
        norm_rows: List[Dict[str, Any]] = []
        for r in (evidence_regions or []):
            if isinstance(r, EvidenceRegion):
                norm_rows.append(
                    {
                        "anatomical_tag": str(r.anatomical_tag or "").strip(),
                        "priority": float(r.priority),
                        "score": float(r.score),
                    }
                )
            elif isinstance(r, dict):
                norm_rows.append(
                    {
                        "anatomical_tag": str(r.get("anatomical_tag", r.get("region_name", r.get("tag", ""))) or "").strip(),
                        "priority": float(r.get("priority", 0.0) or 0.0),
                        "score": float(r.get("score", 0.0) or 0.0),
                    }
                )
        ranked = sorted(norm_rows, key=lambda x: (float(x.get("priority", 0.0)), float(x.get("score", 0.0))), reverse=True)
        for reg in ranked:
            tag = str(reg.get("anatomical_tag", "") or "").strip().lower()
            if (not tag) or (tag in seen):
                continue
            seen.add(tag)
            tags.append(tag)
        return tags

    @staticmethod
    def get_region_crop(evidence_regions: List[EvidenceRegion], region_name: str) -> Dict[str, Any]:
        target = str(region_name or "").strip().lower()
        if not target:
            return {"ok": False, "reason": "empty_region_name"}
        ranked = sorted(
            [r for r in (evidence_regions or []) if isinstance(r, EvidenceRegion)],
            key=lambda x: (float(x.priority), float(x.score)),
            reverse=True,
        )
        for reg in ranked:
            tag = str(reg.anatomical_tag or "").strip().lower()
            if tag != target:
                continue
            crop_path = str(reg.crop_path or "").strip()
            if crop_path:
                return {
                    "ok": True,
                    "region_id": str(reg.region_id),
                    "region_name": tag,
                    "crop_path": crop_path,
                    "source": "crop_path",
                }
            image_path = str(reg.image_path or "").strip()
            if image_path:
                return {
                    "ok": True,
                    "region_id": str(reg.region_id),
                    "region_name": tag,
                    "crop_path": image_path,
                    "source": "image_path_fallback",
                }
            return {
                "ok": False,
                "tool_call_attempted": True,
                "tool_call_succeeded": False,
                "reason": "region_has_no_crop_or_image",
                "region_name": tag,
                "region_id": str(reg.region_id),
            }
        return {
            "ok": False,
            "tool_call_attempted": True,
            "tool_call_succeeded": False,
            "reason": "region_not_found",
            "region_name": target,
        }

    def _resolve_prompt_codex(self, sample: CaseSample, selected_rules: List[Rule]) -> tuple[str, List[Rule]]:
        prompt_rules = _collect_prompt_codex_rules(selected_rules or [])
        if self.cfg.prompt_override.strip():
            prompt = _merge_prompt_with_codex_rules(
                self.cfg.prompt_override,
                prompt_rules,
                sample=sample,
                core_limit=max(0, int(self.cfg.core_rule_limit)),
                case_limit=max(0, int(self.cfg.case_specific_rule_limit)),
                advisory_limit=max(0, int(self.cfg.advisory_shadow_rule_limit)),
            )
            return prompt, prompt_rules
        prompt = _merge_prompt_with_codex_rules(
            "",
            prompt_rules,
            sample=sample,
        )
        return prompt, prompt_rules

    def _append_fixed_region_prior(self, prompt: str) -> str:
        if not bool(self.cfg.fixed_region_prior_prompt):
            return prompt
        text = str(self.cfg.fixed_region_prior_text or "").strip()
        if not text:
            return prompt
        return prompt + "\n\nRegional attention prior:\n- " + text

    @staticmethod
    def _append_bbox_prior(prompt: str, bbox_prior_text: str) -> str:
        txt = str(bbox_prior_text or "").strip()
        if not txt:
            return prompt
        return prompt + "\n\nDetector spatial prior:\n- " + txt

    @staticmethod
    def _append_region_organized_block(prompt: str, block_text: str) -> str:
        txt = str(block_text or "").strip()
        if not txt:
            return prompt
        return (
            prompt
            + "\n\n"
            + txt
            + "\n\nUse the whole image as primary evidence. Do not force unsupported findings."
        )

    def _call_api(self, prompt: str, image_paths: List[str] | None = None) -> str:
        content = [{"type": "text", "text": prompt}]
        for p in (image_paths or []):
            data_url = image_path_to_data_url(p)
            if data_url:
                content.append({"type": "image_url", "image_url": {"url": data_url}})

        payload = {
            "model": self.cfg.model_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "stream": False,
        }
        raw_text, _ = call_chat_completions(
            api_base=self.cfg.api_base,
            api_key=self.cfg.api_key,
            payload=payload,
            timeout=self.cfg.timeout,
            retries=self.cfg.retries,
            backoff_seconds=1.5,
            caller="Generator API",
        )
        return raw_text

    def generate(self, sample: CaseSample, retrieved: List[RetrievedRule]) -> Tuple[str, GenerationTrace]:
        prompt = self.cfg.prompt_override.strip() or _build_prompt(sample, retrieved)
        start = time.time()

        if self.cfg.mode == "api":
            image_path = sample.image_path or sample.context.image_path
            report = self._call_api(prompt=prompt, image_paths=[image_path] if image_path else [])
        else:
            report = _heuristic_report(sample)

        latency_ms = int((time.time() - start) * 1000)
        retrieved_rule_ids = [r.rule.rule_id for r in retrieved]
        normalized_report = " ".join(report.replace("\n", " ").split())
        report_facts = extract_report_facts(normalized_report)

        trace = GenerationTrace(
            case_id=sample.case_id,
            used_rule_ids=retrieved_rule_ids,
            retrieved_rule_ids=retrieved_rule_ids,
            prompt_snapshot=prompt,
            output_report=normalized_report,
            report_facts=report_facts,
            token_usage={},
            latency_ms=latency_ms,
        )
        return trace.output_report, trace

    def generate_from_codex(
        self,
        sample: CaseSample,
        selected_rules: List[Rule],
        *,
        evidence_regions: List[EvidenceRegion] | None = None,
        bbox_prior_text: str = "",
        bbox_prior_regions_used: List[str] | None = None,
        bbox_prior_region_count: int = 0,
    ) -> Dict[str, Any]:
        prompt, prompt_rules = self._resolve_prompt_codex(sample, selected_rules)
        has_bbox_prior = bool(str(bbox_prior_text or "").strip())
        region_prompt_block = ""
        region_bbox_map: Dict[str, Any] = {}
        if has_bbox_prior:
            codex_block = ""
            codex_header = "Clinical Codex Rules\n"
            codex_pos = prompt.find(codex_header)
            if codex_pos >= 0:
                codex_block = prompt[codex_pos:].strip()
                prompt = prompt[:codex_pos].rstrip()

            prompt = _append_regional_attention_prior(prompt)
            region_block = build_region_organized_prompt_block(
                selected_rules=prompt_rules,
                evidence_regions=list(evidence_regions or []),
            )
            region_prompt_block = str(region_block.get("region_codex_prompt", "") or "")
            region_bbox_map = dict(region_block.get("region_bbox_map", {}) or {})
            if region_prompt_block.strip():
                prompt = prompt + "\n\n" + region_prompt_block
            if codex_block:
                prompt = prompt + "\n\n" + codex_block
        prompt = _append_prompt_closing_line(prompt)

        def _fallback(reason: str) -> Dict[str, Any]:
            pred = _heuristic_report(sample)
            facts = extract_report_facts(pred)
            return {
                "pred_report": pred,
                "used_rule_ids": [r.rule_id for r in prompt_rules],
                "report_facts": facts,
                "raw_response": reason,
                "prompt_snapshot": prompt,
                "fixed_region_prior_prompt": bool(self.cfg.fixed_region_prior_prompt),
                "fixed_region_bbox_prior": bool(str(bbox_prior_text or "").strip()),
                "fixed_region_bbox_text": str(bbox_prior_text or "").strip(),
                "fixed_region_bbox_regions_used": list(bbox_prior_regions_used or []),
                "fixed_region_bbox_region_count": int(max(0, int(bbox_prior_region_count))),
                "region_organized_prompt": bool(self.cfg.region_organized_prompt),
                "region_codex_prompt": str(region_prompt_block or ""),
                "region_codex_bbox_map": region_bbox_map,
                "fallback_used": True,
                "generation_backend": "heuristic_fallback",
                "api_error": str(reason or ""),
                "detector_tool": {
                    "enabled": False,
                    "used": False,
                    "attempted": False,
                    "success": False,
                    "tool_call_attempted": False,
                    "tool_call_succeeded": False,
                },
            }

        def _heuristic_result() -> Dict[str, Any]:
            pred = _heuristic_report(sample)
            facts = extract_report_facts(pred)
            return {
                "pred_report": pred,
                "used_rule_ids": [r.rule_id for r in prompt_rules],
                "report_facts": facts,
                "raw_response": "heuristic_mode",
                "prompt_snapshot": prompt,
                "fixed_region_prior_prompt": bool(self.cfg.fixed_region_prior_prompt),
                "fixed_region_bbox_prior": bool(str(bbox_prior_text or "").strip()),
                "fixed_region_bbox_text": str(bbox_prior_text or "").strip(),
                "fixed_region_bbox_regions_used": list(bbox_prior_regions_used or []),
                "fixed_region_bbox_region_count": int(max(0, int(bbox_prior_region_count))),
                "region_organized_prompt": bool(self.cfg.region_organized_prompt),
                "region_codex_prompt": str(region_prompt_block or ""),
                "region_codex_bbox_map": region_bbox_map,
                "fallback_used": False,
                "generation_backend": "heuristic",
                "api_error": "",
                "detector_tool": {
                    "enabled": False,
                    "used": False,
                    "attempted": False,
                    "success": False,
                    "tool_call_attempted": False,
                    "tool_call_succeeded": False,
                },
            }

        if self.cfg.mode != "api":
            return _heuristic_result()
        image_path = sample.image_path or sample.context.image_path
        image_inputs = [image_path] if image_path else []
        try:
            raw = self._call_api(prompt=prompt, image_paths=image_inputs)
            if bool(self.cfg.debug_api_text):
                preview = " ".join(str(raw).replace("\n", " ").split())[:400]
                print(
                    f"[MACE-PROMPT-CHAIN][GENERATOR][RAW-API] case={sample.case_id} "
                    f"preview={preview}"
                )
            pred_report = " ".join(str(raw).replace("\n", " ").split())
            # Backward compatibility: if backend still returns JSON, extract report from JSON.
            if pred_report.startswith("{") and pred_report.endswith("}"):
                data = parse_json_object(pred_report)
                pred_report = " ".join(str(data.get("pred_report", "")).replace("\n", " ").split())
            pred_report = _sanitize_generated_report(pred_report)
            if not pred_report:
                raise ValueError("Generator response missing report text")
            used_rule_ids: List[str] = [str(r.rule_id) for r in prompt_rules]
            report_facts = extract_report_facts(pred_report)
            return {
                "pred_report": pred_report,
                "used_rule_ids": used_rule_ids,
                "report_facts": report_facts,
                "raw_response": raw,
                "prompt_snapshot": prompt,
                "fixed_region_prior_prompt": bool(self.cfg.fixed_region_prior_prompt),
                "fixed_region_bbox_prior": bool(str(bbox_prior_text or "").strip()),
                "fixed_region_bbox_text": str(bbox_prior_text or "").strip(),
                "fixed_region_bbox_regions_used": list(bbox_prior_regions_used or []),
                "fixed_region_bbox_region_count": int(max(0, int(bbox_prior_region_count))),
                "region_organized_prompt": bool(self.cfg.region_organized_prompt),
                "region_codex_prompt": str(region_prompt_block or ""),
                "region_codex_bbox_map": region_bbox_map,
                "fallback_used": False,
                "generation_backend": "api",
                "api_error": "",
                "detector_tool": {
                    "enabled": False,
                    "used": False,
                    "attempted": False,
                    "success": False,
                    "tool_call_attempted": False,
                    "tool_call_succeeded": False,
                },
            }
        except Exception as exc:
            if bool(self.cfg.fail_on_api_error):
                raise
            print(
                f"[MACE-PROMPT-CHAIN][GENERATOR][FALLBACK] case={sample.case_id} "
                f"error={type(exc).__name__}: {exc}"
            )
            out = _fallback(f"{type(exc).__name__}: {exc}")
            out["prompt_snapshot"] = prompt
            return out

    def generate_from_evidence(
        self,
        *,
        sample: CaseSample,
        selected_rules: List[Rule],
        evidence_regions: List[EvidenceRegion],
        region_observations: List[RegionObservation],
    ) -> Dict[str, Any]:
        prior = build_fixed_region_bbox_prior(evidence_regions or [])
        out = self.generate_from_codex(
            sample=sample,
            selected_rules=selected_rules,
            evidence_regions=list(evidence_regions or []),
            bbox_prior_text=str(prior.get("bbox_prior_text", "") or ""),
            bbox_prior_regions_used=list(prior.get("regions_used", []) or []),
            bbox_prior_region_count=int(prior.get("region_count", 0) or 0),
        )
        out["fixed_region_bbox_prior"] = True
        out["fixed_region_bbox_text"] = str(prior.get("bbox_prior_text", "") or "")
        out["fixed_region_bbox_regions_used"] = list(prior.get("regions_used", []) or [])
        out["fixed_region_bbox_region_count"] = int(prior.get("region_count", 0) or 0)
        used_region_ids = []
        for r in (evidence_regions or []):
            if not isinstance(r, EvidenceRegion):
                continue
            rid = str(getattr(r, "region_id", "") or "").strip()
            if rid:
                used_region_ids.append(rid)
        available_regions = self.list_available_regions(list(evidence_regions or []))
        tool_enabled = bool(evidence_regions)
        tool_success = bool(available_regions)
        print(
            f"[MACE-GENERATOR][TOOL-LINK] case={sample.case_id} "
            f"evidence_regions_total={len(evidence_regions or [])} "
            f"available_regions={len(available_regions)} "
            f"used_region_ids={len(used_region_ids)}"
        )
        out["used_evidence_region_ids"] = used_region_ids
        out["detector_tool"] = {
            "enabled": bool(tool_enabled),
            "used": bool(tool_success and used_region_ids),
            "attempted": bool(tool_enabled),
            "success": bool(tool_success),
            "tool_call_attempted": bool(tool_enabled),
            "tool_call_succeeded": bool(tool_success),
        }
        return out




