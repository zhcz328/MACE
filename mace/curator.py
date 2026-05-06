from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from mace.api_client import call_chat_completions
from mace.config import CuratorConfig
from mace.schema import Rule, utc_now_iso
from mace.utils import parse_json_object, stable_signature


@dataclass
class CuratorStats:
    added: int = 0
    merged: int = 0
    skipped: int = 0
    deprecated: int = 0
    llm_refined: int = 0


def _rule_signature(rule_dict: Dict) -> str:
    return stable_signature(
        rule_dict,
        fields=["rule_type", "subtype", "scope", "conditions", "instruction"],
    )


class Curator:
    def __init__(self, cfg: CuratorConfig | None = None):
        self.cfg = cfg or CuratorConfig()
        self.last_api_raw: str = ""
        self.last_api_error: str = ""
        self.last_api_response_json: Dict | None = None
        self.last_api_parse_debug: Dict | None = None

    @staticmethod
    def _parse_json_with_fallback(raw: str) -> Tuple[Dict, Dict]:
        text = str(raw or "")
        dbg: Dict[str, object] = {
            "raw_chars": len(text),
            "had_code_fence": ("```" in text),
            "used_fallback": False,
        }
        try:
            obj = parse_json_object(text)
            dbg["parse_route"] = "raw"
            return obj, dbg
        except Exception as exc_raw:
            dbg["raw_error"] = str(exc_raw)

        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
            dbg["used_fallback"] = True
            dbg["fallback_step"] = "strip_fence"
            dbg["cleaned_chars"] = len(cleaned)
            try:
                obj = parse_json_object(cleaned)
                dbg["parse_route"] = "strip_fence"
                return obj, dbg
            except Exception as exc_fence:
                dbg["strip_fence_error"] = str(exc_fence)

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            candidate = cleaned[start : end + 1]
            dbg["used_fallback"] = True
            dbg["fallback_step"] = "brace_slice"
            dbg["brace_slice_chars"] = len(candidate)
            try:
                obj = parse_json_object(candidate)
                dbg["parse_route"] = "brace_slice"
                return obj, dbg
            except Exception as exc_slice:
                dbg["brace_slice_error"] = str(exc_slice)

        raise ValueError(f"Curator JSON parse failed. debug={dbg}")

    def _call_api(self, payload: Dict) -> Dict:
        self.last_api_raw = ""
        self.last_api_error = ""
        self.last_api_response_json = None
        self.last_api_parse_debug = None
        try:
            raw, data = call_chat_completions(
                api_base=self.cfg.api_base,
                api_key=self.cfg.api_key,
                payload=payload,
                timeout=self.cfg.timeout,
                retries=self.cfg.retries,
                backoff_seconds=1.2,
                caller="Curator API",
            )
            self.last_api_raw = raw
            self.last_api_response_json = data if isinstance(data, dict) else None
            parsed, dbg = self._parse_json_with_fallback(raw)
            self.last_api_parse_debug = dbg
            return parsed
        except Exception as exc:
            self.last_api_error = str(exc) if str(exc).strip() else "unknown error"
            if self.last_api_parse_debug is None:
                self.last_api_parse_debug = {"exception": self.last_api_error}
            raise RuntimeError(f"Curator API failed: {exc}")

    def _refine_candidates_with_api(self, base_rules: List[Rule], candidate_rules: List[Dict]) -> List[Dict]:
        if not candidate_rules:
            return []
        if not self.cfg.model_name:
            return candidate_rules

        prompt = (
            "You are the MACE EDA aggregation module for chest X-ray report rules.\n"
            "Given existing rules and candidate rules, return ONLY valid JSON with key 'candidate_rules'.\n"
            "Requirements:\n"
            "1) Remove duplicates and low-information rules.\n"
            "2) Keep rules specific, testable, and non-contradictory.\n"
            "3) Preserve Clinical Codex schema compatibility.\n"
            "4) Prefer setting new rules to status='shadow'.\n"
            "No markdown."
        )
        payload = {
            "existing_rules": [r.to_dict() for r in base_rules],
            "candidate_rules": candidate_rules,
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
            out = self._call_api(req)
            rows = out.get("candidate_rules", [])
            if isinstance(rows, list):
                return rows
        except Exception:
            pass
        return candidate_rules

    def merge_rules(self, base_rules: List[Rule], candidate_rules: List[Dict]) -> Tuple[List[Rule], CuratorStats]:
        stats = CuratorStats()
        if self.cfg.mode == "api":
            refined = self._refine_candidates_with_api(base_rules, candidate_rules)
            if refined is not candidate_rules:
                stats.llm_refined = len(refined)
            candidate_rules = refined

        existing = {r.rule_id: r for r in base_rules}
        signatures = {_rule_signature(r.to_dict()): r.rule_id for r in base_rules}

        for cand in candidate_rules:
            sig = _rule_signature(cand)
            if sig in signatures:
                rid = signatures[sig]
                ex = existing[rid]
                ex.evidence.support += 1
                ex.evidence.failure += 1
                ex.lifecycle.updated_at = utc_now_iso()
                stats.merged += 1
                continue

            try:
                rule = Rule.from_dict(cand)
                rule.lifecycle.created_at = utc_now_iso()
                rule.lifecycle.updated_at = utc_now_iso()
                existing[rule.rule_id] = rule
                signatures[sig] = rule.rule_id
                stats.added += 1
            except Exception:
                stats.skipped += 1

        # lightweight pruning: deprecate active rules with heavy failure ratio.
        for rule in existing.values():
            support = rule.evidence.support
            if support >= 10:
                failure_ratio = rule.evidence.failure / max(1, support)
                if failure_ratio > 0.8 and rule.status == "active":
                    rule.status = "deprecated"
                    rule.lifecycle.updated_at = utc_now_iso()
                    stats.deprecated += 1

        return sorted(existing.values(), key=lambda x: x.rule_id), stats

    @staticmethod
    def _is_low_value_draft_text(text: str) -> bool:
        t = str(text or "").strip().lower()
        if not t:
            return True
        if re.match(r"^address errors related to\b", t):
            return True
        if re.match(r"^do not repeat\b.*errors?$", t):
            return True
        if "errors related to" in t:
            return True
        return False

    @classmethod
    def _normalize_and_validate_shadow_draft(cls, row: Dict) -> Dict | None:
        if not isinstance(row, dict):
            return None
        trigger = str(row.get("trigger", "")).strip()
        do_list = row.get("DO", row.get("do", []))
        dont_list = row.get("DONT", row.get("dont", []))
        if not isinstance(do_list, list):
            do_list = [str(do_list)] if str(do_list).strip() else []
        if not isinstance(dont_list, list):
            dont_list = [str(dont_list)] if str(dont_list).strip() else []
        do_list = [str(x).strip() for x in do_list if str(x).strip()]
        dont_list = [str(x).strip() for x in dont_list if str(x).strip()]

        # Strict minimum schema: trigger + do + dont.
        if not trigger or not do_list or not dont_list:
            return None

        # Drop low-value rephrased "address/repeat errors" shells.
        if cls._is_low_value_draft_text(trigger):
            return None
        if all(cls._is_low_value_draft_text(x) for x in do_list):
            return None
        if all(cls._is_low_value_draft_text(x) for x in dont_list):
            return None

        out = dict(row)
        out["trigger"] = trigger
        out["DO"] = do_list
        out["DONT"] = dont_list
        return out

    @classmethod
    def _sanitize_draft_lists(cls, data: Dict) -> Dict:
        out = dict(data or {})
        sanitized_shadow: List[Dict] = []
        for row in out.get("shadow_rule_drafts", []) or []:
            norm = cls._normalize_and_validate_shadow_draft(row)
            if norm is not None:
                norm["rule_family"] = cls._infer_rule_family_from_row(norm)
                norm["candidate_value_score"] = cls._candidate_value_score_from_row(norm)
                sanitized_shadow.append(norm)
        sanitized_evidence: List[Dict] = []
        for row in out.get("evidence_usage_rule_drafts", []) or []:
            norm = cls._normalize_and_validate_shadow_draft(row)
            if norm is not None:
                norm["rule_family"] = cls._infer_rule_family_from_row(norm)
                norm["candidate_value_score"] = cls._candidate_value_score_from_row(norm)
                sanitized_evidence.append(norm)
        out["shadow_rule_drafts"] = sanitized_shadow
        out["evidence_usage_rule_drafts"] = sanitized_evidence
        return out

    @staticmethod
    def _norm_topic(topic: str) -> str:
        s = re.sub(r"[^a-z0-9]+", "_", str(topic).lower()).strip("_")
        aliases = {
            "avoid_default_normal_report": "normal_template_overuse",
            "do_not_default_to_normal_report": "normal_template_overuse",
            "normal_report_overuse": "normal_template_overuse",
            "underreporting_subtle_finding": "underreporting_subtle_abnormality",
            "small_visible_abnormality_omission": "underreporting_subtle_abnormality",
            "pleural_detail_interpretation_from_crop_only": "pleural_detail_interpretation",
            "mediastinal_region_focal_claim_from_crop_only": "mediastinal_region_focal_claim",
            "left_lower_lung_focal_claim_from_crop_only": "left_lower_lung_focal_claim",
            "right_lower_lung_focal_claim_from_crop_only": "right_lower_lung_focal_claim",
        }
        return aliases.get(s, s or "unspecified_topic")

    @staticmethod
    def _is_artifact_topic(topic: str) -> bool:
        t = re.sub(r"[^a-z0-9]+", "_", str(topic or "").strip().lower()).strip("_")
        if not t:
            return True
        artifact_patterns = (
            "heuristic",
            "neutral_region_note",
            "crop_only_heuristic",
            "from_heuristic_analyzer",
            "high_confidence_focal_conclusion_from_heuristic",
            "focal_claim_from_crop_only_heuristic",
        )
        return any(p in t for p in artifact_patterns)

    @staticmethod
    def _is_medical_rule_topic(topic: str) -> bool:
        t = str(topic or "").strip().lower()
        if not t:
            return False
        medical_markers = (
            "effusion",
            "pneumothorax",
            "consolidation",
            "opacity",
            "cardiac",
            "cardiomediastinal",
            "mediast",
            "cpa",
            "laterality",
            "normal",
            "lung",
            "pleural",
            "trachea",
            "carina",
        )
        return any(m in t for m in medical_markers)

    @staticmethod
    def _is_high_value_content_topic(topic: str) -> bool:
        t = str(topic or "").strip().lower()
        if not t:
            return False
        markers = (
            "device",
            "line",
            "tube",
            "picc",
            "enteric",
            "pacer",
            "interval",
            "new",
            "unchanged",
            "improved",
            "resolved",
            "pleural",
            "effusion",
            "pneumothorax",
            "edema",
            "vascular",
            "congestion",
            "atelect",
            "laterality",
            "location",
            "cardiomediastinal",
            "cardiac silhouette",
            "opacity",
            "airspace",
        )
        return any(x in t for x in markers)

    @staticmethod
    def _is_low_actionability_topic(topic: str) -> bool:
        t = str(topic or "").strip().lower()
        if not t:
            return True
        txt = re.sub(r"[_\-]+", " ", t)
        process_suffix = (" assessment", " evaluation", " interpretation")
        actionable_markers = (
            "mismatch",
            "missing",
            "omission",
            "omit",
            "under",
            "over",
            "exclude",
            "exclusion",
            "support",
            "conflict",
            "inconsistent",
            "contradict",
            "halluc",
            "effusion",
            "pneumothorax",
            "opacity",
            "consolidation",
            "atelect",
            "edema",
            "infiltrate",
            "enlarge",
            "cardiomegaly",
            "airspace",
            "abnormal",
            "lesion",
            "device",
            "tube",
            "line",
        )
        has_action = any(k in txt for k in actionable_markers)
        high_value_content = Curator._is_high_value_content_topic(txt)
        if txt.endswith(process_suffix) and not has_action and not high_value_content:
            return True
        if txt.startswith("whole image context for ") or txt.startswith("whole_image_context_for_"):
            return True
        tokens = [x for x in txt.split() if x]
        anatomy_tokens = {
            "left",
            "right",
            "bilateral",
            "lung",
            "lungs",
            "lobe",
            "lobar",
            "zone",
            "region",
            "upper",
            "middle",
            "lower",
            "apical",
            "basal",
            "mediastinal",
            "mediastinum",
            "trachea",
            "carina",
            "heart",
            "cardiac",
            "silhouette",
            "cpa",
            "costophrenic",
            "pleural",
            "hilum",
            "hilar",
        }
        token_set = set(tokens)
        if tokens and token_set.issubset(anatomy_tokens) and not has_action and not high_value_content:
            return True
        if (
            len(tokens) <= 5
            and any(x in token_set for x in {"zone", "region", "lung", "mediastinum", "trachea", "carina"})
            and not has_action
            and not high_value_content
        ):
            return True
        return False

    @staticmethod
    def _infer_rule_family_from_text(text: str) -> str:
        t = str(text or "").strip().lower()
        caution_markers = (
            "whole-image context",
            "whole image context",
            "multi-region support",
            "multi region support",
            "cross-check before exclusion",
            "crosscheck before",
            "before exclusion",
            "avoid definitive",
            "broad exclusion",
            "require_",
            "must_check_",
            "needs_multi_region_support",
            "before_definitive_normal",
        )
        if any(x in t for x in caution_markers):
            return "caution"
        return "content"

    @classmethod
    def _infer_rule_family_from_row(cls, row: Dict) -> str:
        fields = [
            str(row.get("topic", "")),
            str(row.get("source_topic", "")),
            str(row.get("title", "")),
            str(row.get("rule_category", "")),
            str(row.get("trigger", "")),
            " ".join(str(x) for x in (row.get("DO", []) or [])),
            " ".join(str(x) for x in (row.get("DONT", []) or [])),
            str(row.get("rationale", "")),
        ]
        text = " ".join(fields)
        return cls._infer_rule_family_from_text(text)

    @staticmethod
    def _candidate_value_score_from_text(text: str) -> float:
        t = str(text or "").strip().lower()
        score = 0.0
        plus_terms = (
            "device",
            "line",
            "tube",
            "picc",
            "enteric",
            "pacer",
            "interval",
            "new",
            "unchanged",
            "improved",
            "resolved",
            "pleural findings",
            "pleural effusion",
            "pneumothorax",
            "consolidation",
            "focal airspace opacity",
            "edema",
            "vascular congestion",
            "bibasal",
            "atelectatic",
            "laterality",
            "location consistency",
            "airspace opacity",
            "cardiac silhouette",
            "cardiomegaly",
            "ap portable",
        )
        minus_terms = (
            "whole-image context",
            "whole image context",
            "multi-region support",
            "multi region support",
            "before exclusion",
            "avoid definitive",
            "broad exclusion",
            "cross-check before exclusion",
            "crosscheck before exclusion",
        )
        for term in plus_terms:
            if term in t:
                score += 1.0
        for term in minus_terms:
            if term in t:
                score -= 1.0
        action_words = (
            "report",
            "mention",
            "assess",
            "check",
            "confirm",
            "use",
            "preserve",
            "avoid",
            "include",
            "state",
            "do not",
        )
        finding_words = (
            "effusion",
            "pneumothorax",
            "opacity",
            "consolidation",
            "edema",
            "atelect",
            "cardio",
            "mediast",
            "device",
            "line",
            "tube",
            "silhouette",
            "interval",
        )
        if not any(x in t for x in action_words):
            score -= 0.8
        if not any(x in t for x in finding_words):
            score -= 0.8
        return float(score)

    @classmethod
    def _candidate_value_score_from_row(cls, row: Dict) -> float:
        fields = [
            str(row.get("topic", "")),
            str(row.get("source_topic", "")),
            str(row.get("title", "")),
            str(row.get("trigger", "")),
            " ".join(str(x) for x in (row.get("DO", []) or [])),
            " ".join(str(x) for x in (row.get("DONT", []) or [])),
            str(row.get("rationale", "")),
        ]
        return cls._candidate_value_score_from_text(" ".join(fields))

    @staticmethod
    def _map_visual_signal_to_content_topic(text: str) -> str:
        t = str(text or "").strip().lower()
        if not t:
            return ""
        if any(x in t for x in ("device", "line", "tube", "picc", "enteric", "pacer", "cavoatrial")):
            return "report_supported_devices_and_line_positions"
        if any(x in t for x in ("interval", "new", "unchanged", "improved", "resolved")):
            return "preserve_supported_interval_change_language"
        if any(x in t for x in ("costophrenic", "cpa", "pleural fluid", "effusion", "pleural")):
            return "report_supported_pleural_findings"
        if any(x in t for x in ("focal airspace", "airspace opacity", "focal opacity", "consolidation", "opacity")):
            return "report_supported_focal_lung_opacity"
        if any(x in t for x in ("edema", "vascular congestion", "interstitial congestion", "atelectatic", "atelect")):
            return "report_supported_parenchymal_and_congestive_findings"
        if any(x in t for x in ("cardiac silhouette", "cardiomediastinal", "cardiomegaly", "enlarged cardiac")):
            return "avoid_undercalling_cardiac_silhouette_size"
        if any(x in t for x in ("laterality", "left", "right", "anatomic location", "location consistency")):
            return "avoid_laterality_mismatch_in_report"
        return ""

    @classmethod
    def _visual_lesson_to_content_topic(cls, lesson: Dict) -> str:
        if not isinstance(lesson, dict):
            return ""
        fields = [
            str(lesson.get("visual_pattern", "")),
            str(lesson.get("distribution_or_location", "")),
            str(lesson.get("support_condition", "")),
            str(lesson.get("safe_report_action", "")),
            str(lesson.get("avoid_overcall", "")),
        ]
        return cls._map_visual_signal_to_content_topic(" ".join(fields))

    @staticmethod
    def _to_generation_rule_topic(topic: str) -> str:
        t = str(topic or "").strip().lower()
        if not t:
            return "avoid_unspecified_reporting_error"
        if any(x in t for x in ("device", "line", "tube", "picc", "enteric", "pacer", "cavoatrial junction")):
            return "report_supported_devices_and_line_positions"
        if any(x in t for x in ("interval", "new", "unchanged", "improved", "resolved")):
            return "preserve_supported_interval_change_language"
        if any(x in t for x in ("pleural", "costophrenic", "cpa")):
            return "report_supported_pleural_findings"
        if any(x in t for x in ("edema", "vascular congestion", "atelect", "airspace")):
            return "report_supported_parenchymal_and_congestive_findings"
        if "cardiac" in t or "cardiomediastinal" in t:
            return "avoid_undercalling_cardiac_silhouette_size"
        if "effusion" in t:
            return "report_supported_pleural_effusion_when_present"
        if "pneumothorax" in t:
            return "report_supported_pneumothorax_when_present"
        if "consolidation" in t or "opacity" in t:
            return "report_supported_focal_lung_opacity"
        if "laterality" in t:
            return "avoid_laterality_mismatch_in_report"
        if "normal" in t:
            return "avoid_definitive_normal_when_evidence_is_conflicting"
        if t.startswith(("avoid_", "prefer_", "report_")):
            return t
        return f"avoid_{t}"

    @staticmethod
    def _to_evidence_usage_rule_topic(topic: str) -> str:
        t = str(topic or "").strip().lower()
        if not t:
            return ""
        if "cardiac" in t or "cardiomediastinal" in t:
            return "require_whole_image_context_before_cardiac_size_assessment"
        if "effusion" in t and "cpa" in t:
            return "must_check_bilateral_cpa_before_effusion_exclusion"
        if "costophrenic" in t or "pleural_detail" in t:
            return "must_check_bilateral_cpa_before_effusion_exclusion"
        if "effusion" in t:
            return "require_bilateral_pleural_region_check_before_effusion_exclusion"
        if "pneumothorax" in t:
            return "require_apical_and_pleural_margin_checks_before_pneumothorax_exclusion"
        if "consolidation" in t or "opacity" in t:
            return "require_multi_lung_region_crosscheck_before_consolidation_exclusion"
        if "lower_lung" in t or "lung_zone" in t:
            return "require_multi_lung_region_crosscheck_before_consolidation_exclusion"
        if "left_lung" in t or "right_lung" in t:
            return "needs_multi_region_support_before_definitive_normal_conclusion"
        if "mediast" in t:
            return "require_whole_image_context_before_mediastinal_conclusion"
        if "laterality" in t:
            return "require_same_side_region_support_for_laterality_claims"
        if "normal" in t:
            return "needs_multi_region_support_before_definitive_normal_conclusion"
        if "assessment" in t or "interpretation" in t or "evaluation" in t:
            return ""
        if t.startswith(("require_", "must_check_", "needs_")):
            return t
        return ""

    @staticmethod
    def _judge_promotable_topic(
        *,
        topic_name: str,
        rule_category: str,
        support_count: int,
        source_regions: List[str],
        unsupported_claims: List[str],
    ) -> Tuple[bool, List[str]]:
        reasons: List[str] = []
        t = str(topic_name or "").strip().lower()
        if not t:
            return False, ["empty_topic"]
        if not Curator._is_medical_rule_topic(t):
            reasons.append("non_medical_topic")
        actionable_markers = ("require", "must", "avoid", "report", "check", "exclude", "consistency", "support")
        has_actionable_marker = any(m in t for m in actionable_markers)
        high_value_content = Curator._is_high_value_content_topic(t)
        generation_mappable = any(x in t for x in ("assessment", "interpretation", "focal_claim", "size")) or high_value_content
        if rule_category == "generation":
            # Generation topics may originate as clinical assessment clusters and
            # still be promotable if they can be rewritten to avoid/report-style rules.
            if not (has_actionable_marker or generation_mappable):
                reasons.append("low_actionability")
        else:
            if not has_actionable_marker:
                reasons.append("low_actionability")
        has_constraint = bool(source_regions) or bool(unsupported_claims)
        if rule_category == "evidence_usage":
            if "before_final_conclusion" in t:
                reasons.append("low_specificity")
            if not has_constraint:
                reasons.append("missing_evidence_constraint")
            if int(support_count) < 2:
                reasons.append("low_support")
        else:
            # generation rules are report-behavior rules, not region-gating rules
            min_support = 2 if high_value_content else 3
            if int(support_count) < min_support:
                reasons.append("low_support")
        return (len(reasons) == 0), reasons

    @staticmethod
    def _topic_to_shadow_rule(topic_id: str, topic_name: str, source_topics: List[str], support_count: int) -> Dict:
        rule_topic = Curator._to_generation_rule_topic(topic_name)
        templates = {
            "normal_template_overuse": {
                "title": "Avoid normal-template overuse",
                "DO": [
                    "Mention subtle but visible abnormalities instead of defaulting to a normal-template impression."
                ],
                "DONT": [
                    "Do not output normal-template impression when image-supported abnormalities are present."
                ],
                "rationale": "Frequent normal-template overuse suppresses clinically relevant findings.",
            },
            "underreporting_subtle_abnormality": {
                "title": "Report subtle but visible abnormalities",
                "DO": [
                    "Include subtle but image-supported findings in Findings or Impression."
                ],
                "DONT": [
                    "Do not omit subtle abnormalities that are clinically meaningful."
                ],
                "rationale": "Repeated omission of subtle abnormalities hurts recall and downstream safety.",
            },
            "avoid_laterality_mismatch_in_report": {
                "title": "Keep left/right laterality consistent",
                "DO": ["Use laterality explicitly when side-specific findings are present."],
                "DONT": ["Do not swap left and right findings."],
                "rationale": "Laterality mismatch is clinically unsafe and highly actionable.",
            },
            "avoid_undercalling_cardiac_silhouette_size": {
                "title": "Assess cardiomediastinal silhouette with projection awareness",
                "DO": ["Assess cardiomediastinal silhouette when supported and use projection-aware wording."],
                "DONT": ["Do not overcall cardiomegaly on AP portable projection alone."],
                "rationale": "Projection-aware cardiac size assessment reduces systematic overcalling.",
            },
            "report_supported_devices_and_line_positions": {
                "title": "Report support devices and line/tube position when visible",
                "DO": ["Describe support devices, lines, or tubes and position only when image-supported."],
                "DONT": ["Do not omit visible support devices or obvious malposition cues."],
                "rationale": "Device/line findings are high-value and frequently underreported.",
            },
            "preserve_supported_interval_change_language": {
                "title": "Preserve interval change wording when supported",
                "DO": ["Use interval-change wording (new/unchanged/improved/resolved) only when evidence supports it."],
                "DONT": ["Do not invent interval change statements without support."],
                "rationale": "Correct interval language improves longitudinal clinical utility.",
            },
            "report_supported_pleural_findings": {
                "title": "Report pleural findings when supported",
                "DO": ["Mention pleural findings such as pleural effusion or pleural thickening when supported."],
                "DONT": ["Do not ignore visible pleural findings."],
                "rationale": "Pleural findings are clinically important and often actionable.",
            },
            "report_supported_parenchymal_and_congestive_findings": {
                "title": "Report supported parenchymal/congestive findings",
                "DO": ["Report supported focal airspace opacity, edema, vascular congestion, or atelectatic change."],
                "DONT": ["Do not suppress supported parenchymal or congestive findings."],
                "rationale": "These findings strongly affect clinical interpretation and acuity.",
            },
        }
        tpl = templates.get(
            rule_topic,
            {
                "title": topic_name.replace("_", " ").title(),
                "DO": [f"When evidence supports {topic_name}, include a specific and clinically standard statement."],
                "DONT": [f"Do not omit supported findings related to {topic_name}."],
                "rationale": "Derived from repeated missing-rule topics and converted to an executable content rule.",
            },
        )
        return {
            "rule_id": topic_id.replace("T", "S", 1),
            "topic": rule_topic,
            "source_topic": topic_name,
            "rule_category": "generation",
            "rule_family": "content",
            "status": "shadow",
            "trigger": f"When errors repeatedly occur around topic '{topic_name}'.",
            "DO": tpl["DO"],
            "DONT": tpl["DONT"],
            "rationale": tpl["rationale"],
            "source_topics": source_topics,
            "support_count": support_count,
            "candidate_value_score": Curator._candidate_value_score_from_text(
                " ".join([rule_topic, tpl["title"], " ".join(tpl["DO"]), " ".join(tpl["DONT"]), tpl["rationale"]])
            ),
        }

    @staticmethod
    def _topic_to_evidence_usage_shadow_rule(
        *,
        topic_id: str,
        topic_name: str,
        support_count: int,
        source_regions: List[str],
        unsupported_claims: List[str],
    ) -> Dict:
        rule_topic = Curator._to_evidence_usage_rule_topic(topic_name)
        templates = {
            "must_check_bilateral_cpa_before_effusion_exclusion": {
                "title": "Check bilateral CPA before ruling out pleural effusion",
                "DO": [
                    "Before concluding no pleural effusion, explicitly review both costophrenic angles."
                ],
                "DONT": [
                    "Do not rule out pleural effusion using one-sided or weak CPA evidence."
                ],
                "rationale": "Effusion exclusion requires reliable bilateral CPA evidence.",
            },
            "require_bilateral_pleural_region_check_before_effusion_exclusion": {
                "title": "Require bilateral pleural region check before effusion exclusion",
                "DO": ["Review bilateral pleural bases/CPA regions before excluding pleural effusion."],
                "DONT": ["Do not exclude effusion from a single unilateral weak region cue."],
                "rationale": "Bilateral pleural review reduces false-negative effusion conclusions.",
            },
            "require_apical_and_pleural_margin_checks_before_pneumothorax_exclusion": {
                "title": "Check apices and pleural margins before ruling out pneumothorax",
                "DO": ["Review lung apices and pleural margins before excluding pneumothorax."],
                "DONT": ["Do not state no pneumothorax without region support."],
                "rationale": "Pneumothorax exclusion should be region-supported.",
            },
            "require_multi_lung_region_crosscheck_before_consolidation_exclusion": {
                "title": "Require multi-lung-region crosscheck before consolidation exclusion",
                "DO": ["Cross-check at least bilateral lower lung regions before excluding focal consolidation."],
                "DONT": ["Do not exclude consolidation from one weak local crop cue."],
                "rationale": "Consolidation exclusion needs multi-region lung evidence.",
            },
            "require_whole_image_context_before_cardiac_size_assessment": {
                "title": "Require whole-image context for cardiac size assessment",
                "DO": ["Use whole-image cardiomediastinal context when assessing cardiac silhouette size."],
                "DONT": ["Do not make definitive cardiac size conclusions from isolated regional crop evidence."],
                "rationale": "Cardiac size requires global thoracic context.",
            },
            "require_whole_image_context_before_mediastinal_conclusion": {
                "title": "Require whole-image context before mediastinal conclusion",
                "DO": ["Use global mediastinal context before finalizing mediastinal conclusions."],
                "DONT": ["Do not finalize mediastinal conclusion from a single local cue."],
                "rationale": "Mediastinal interpretation is global-context dependent.",
            },
            "require_same_side_region_support_for_laterality_claims": {
                "title": "Require same-side region support for laterality claims",
                "DO": ["Ensure side-specific findings are supported by same-side region evidence."],
                "DONT": ["Do not assert left/right findings without same-side evidence."],
                "rationale": "Laterality errors are high-risk and preventable with side-constrained checks.",
            },
            "needs_multi_region_support_before_definitive_normal_conclusion": {
                "title": "Need multi-region support before definitive normal conclusion",
                "DO": ["Require multiple key regions to support a definitive normal conclusion."],
                "DONT": ["Do not issue definitive normal conclusion with sparse or single-region support."],
                "rationale": "Definitive normal conclusions need broad regional support.",
            },
        }
        tpl = templates.get(
            topic_name,
            {
                "title": topic_name.replace("_", " ").title(),
                "DO": [f"Add explicit evidence-usage checks for {topic_name} before final conclusions."],
                "DONT": [f"Do not make definitive claims without required region evidence for {topic_name}."],
                "rationale": "Derived from region-aware reflection patterns.",
            },
        )
        return {
            "rule_id": topic_id.replace("E", "SE", 1),
            "topic": rule_topic,
            "source_topic": topic_name,
            "rule_category": "evidence_usage",
            "rule_family": "caution",
            "status": "shadow",
            "trigger": f"When making conclusions related to '{topic_name}'.",
            "DO": tpl["DO"],
            "DONT": tpl["DONT"],
            "rationale": tpl["rationale"],
            "support_count": int(support_count),
            "source_regions": sorted(set([str(x).strip() for x in source_regions if str(x).strip()])),
            "unsupported_claims": sorted(set([str(x).strip() for x in unsupported_claims if str(x).strip()])),
            "candidate_value_score": Curator._candidate_value_score_from_text(
                " ".join([rule_topic, tpl["title"], " ".join(tpl["DO"]), " ".join(tpl["DONT"]), tpl["rationale"]])
            ),
        }

    @staticmethod
    def _pick_rulebank_exemplars(rule_bank_rules: List[Rule], max_items: int = 5) -> List[Dict]:
        rows: List[Dict] = []
        for r in rule_bank_rules or []:
            try:
                d = r.to_dict()
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            text = " ".join(
                [
                    str(d.get("rule_id", "")),
                    str(d.get("title", "")),
                    str(d.get("subtype", "")),
                    str((d.get("instruction", {}) or {}).get("summary", "")),
                    " ".join(str(x) for x in (((d.get("instruction", {}) or {}).get("do", []) or []))),
                    " ".join(str(x) for x in (((d.get("instruction", {}) or {}).get("dont", []) or []))),
                ]
            ).lower()
            score = 0
            if "laterality" in text or "left" in text or "right" in text:
                score += 2
            if "portable" in text and "cardio" in text:
                score += 2
            if any(x in text for x in ("device", "line", "tube", "picc", "enteric", "pacer")):
                score += 2
            if any(x in text for x in ("interval", "new", "unchanged", "improved", "resolved")):
                score += 2
            if any(x in text for x in ("pleural effusion", "pneumothorax", "opacity", "edema", "atelect")):
                score += 1
            rows.append({"score": score, "row": d})
        rows = sorted(rows, key=lambda x: (int(x["score"]), str((x["row"] or {}).get("rule_id", ""))), reverse=True)
        chosen = [x["row"] for x in rows if int(x["score"]) > 0][:max_items]
        if len(chosen) < 3:
            fallback = [x["row"] for x in rows if x["row"] not in chosen]
            chosen.extend(fallback[: max(0, 3 - len(chosen))])
        out: List[Dict] = []
        for d in chosen[:max_items]:
            instr = d.get("instruction", {}) if isinstance(d.get("instruction", {}), dict) else {}
            out.append(
                {
                    "rule_id": str(d.get("rule_id", "")),
                    "title": str(d.get("title", "")),
                    "subtype": str(d.get("subtype", "")),
                    "summary": str(instr.get("summary", instr.get("template_hint", ""))),
                    "do": list(instr.get("do", []) or []),
                    "dont": list(instr.get("dont", []) or []),
                }
            )
        return out

    def curate_from_reflections(self, *, reflections: List[Dict], rule_bank_rules: List[Rule]) -> Dict:
        mapped_counter: Dict[str, Dict[str, int]] = {}
        for row in reflections:
            for rid in row.get("matched_rule_ids", []) or []:
                stats = mapped_counter.setdefault(str(rid), {"count": 0, "violated_count": 0})
                stats["count"] += 1
            for rid in row.get("violated_rule_ids", []) or []:
                stats = mapped_counter.setdefault(str(rid), {"count": 0, "violated_count": 0})
                stats["violated_count"] += 1

        rule_topic_map = {r.rule_id: (r.subtype or r.title or "unspecified_topic") for r in rule_bank_rules}
        mapped_to_existing = []
        for rid, stat in sorted(mapped_counter.items(), key=lambda x: (-x[1]["violated_count"], -x[1]["count"], x[0])):
            _ = self._norm_topic(rule_topic_map.get(rid, "unspecified_topic"))  # keep for future debugging parity
            mapped_to_existing.append(
                {
                    "rule_id": rid,
                    "violation_count": stat["violated_count"],
                    "match_count": stat["count"],
                }
            )

        topic_bucket: Dict[str, Dict] = {}
        for row in reflections:
            case_id = row.get("case_id", "")
            for raw_topic in row.get("missing_rule_topics", []) or []:
                if self._is_artifact_topic(raw_topic):
                    continue
                name = self._norm_topic(raw_topic)
                if self._is_artifact_topic(name):
                    continue
                if not self._is_medical_rule_topic(name):
                    continue
                if self._is_low_actionability_topic(name):
                    continue
                bucket = topic_bucket.setdefault(
                    name,
                    {"aliases": set(), "count": 0, "example_case_ids": []},
                )
                bucket["aliases"].add(str(raw_topic))
                bucket["count"] += 1
                if case_id and len(bucket["example_case_ids"]) < 3 and case_id not in bucket["example_case_ids"]:
                    bucket["example_case_ids"].append(case_id)
            region_aware = row.get("region_aware", {})
            if isinstance(region_aware, dict):
                for lesson in region_aware.get("visual_lessons", []) or []:
                    content_topic = self._visual_lesson_to_content_topic(lesson)
                    if not content_topic:
                        continue
                    bucket = topic_bucket.setdefault(
                        content_topic,
                        {"aliases": set(), "count": 0, "example_case_ids": []},
                    )
                    safe_action = str((lesson or {}).get("safe_report_action", "")).strip()
                    pattern = str((lesson or {}).get("visual_pattern", "")).strip()
                    if safe_action:
                        bucket["aliases"].add(safe_action)
                    if pattern:
                        bucket["aliases"].add(pattern)
                    bucket["count"] += 1
                    if case_id and len(bucket["example_case_ids"]) < 3 and case_id not in bucket["example_case_ids"]:
                        bucket["example_case_ids"].append(case_id)

        merged_topics: List[str] = []
        intermediate_topics: List[Dict[str, object]] = []
        promotable_rule_topics: List[Dict[str, object]] = []
        shadow_rule_drafts: List[Dict] = []
        evidence_usage_rule_drafts: List[Dict] = []
        needs_human_review: List[str] = []
        rejected_topics: List[str] = []
        for idx, (topic_name, stat) in enumerate(
            sorted(topic_bucket.items(), key=lambda x: (-x[1]["count"], x[0])), start=1
        ):
            support_count = int(stat["count"])
            merged_topics.append(topic_name)
            promotable, reasons = self._judge_promotable_topic(
                topic_name=topic_name,
                rule_category="generation",
                support_count=support_count,
                source_regions=[],
                unsupported_claims=[],
            )
            topic_row = {
                "topic": topic_name,
                "rule_category": "generation",
                "rule_family": "content",
                "candidate_value_score": self._candidate_value_score_from_text(topic_name),
                "support_count": support_count,
                "source_topics": [topic_name],
            }
            if promotable:
                promotable_rule_topics.append(topic_row)
                topic_id = f"T{idx:03d}"
                shadow_rule_drafts.append(
                    self._topic_to_shadow_rule(topic_id, topic_name, source_topics=[topic_name], support_count=support_count)
                )
                needs_human_review.append(topic_id)
            else:
                topic_row["non_promotable_reasons"] = reasons
                intermediate_topics.append(topic_row)
                rejected_topics.append(topic_name)

        evidence_topic_bucket: Dict[str, Dict[str, object]] = {}
        for row in reflections:
            case_id = str(row.get("case_id", "")).strip()
            region_aware = row.get("region_aware", {})
            if not isinstance(region_aware, dict):
                continue
            topics = region_aware.get("region_rule_suggestions", []) or []
            maps = region_aware.get("region_to_error_map", []) or []
            unsupported_claims = region_aware.get("unsupported_claims", []) or []
            for raw_topic in topics:
                if self._is_artifact_topic(raw_topic):
                    continue
                topic_name = self._norm_topic(raw_topic)
                if self._is_low_actionability_topic(topic_name):
                    continue
                mapped_content_topic = self._map_visual_signal_to_content_topic(topic_name)
                if mapped_content_topic:
                    bucket = topic_bucket.setdefault(
                        mapped_content_topic,
                        {"aliases": set(), "count": 0, "example_case_ids": []},
                    )
                    bucket["aliases"].add(str(raw_topic))
                    bucket["count"] += 1
                    if case_id and len(bucket["example_case_ids"]) < 3 and case_id not in bucket["example_case_ids"]:
                        bucket["example_case_ids"].append(case_id)
                    continue
                evidence_topic_name = self._to_evidence_usage_rule_topic(topic_name)
                if not evidence_topic_name:
                    continue
                if self._is_artifact_topic(topic_name) or self._is_artifact_topic(evidence_topic_name):
                    continue
                if not self._is_medical_rule_topic(topic_name):
                    continue
                bucket = evidence_topic_bucket.setdefault(
                    evidence_topic_name,
                    {"count": 0, "regions": set(), "unsupported_claims": set()},
                )
                bucket["count"] = int(bucket.get("count", 0)) + 1
                if isinstance(unsupported_claims, list):
                    for claim in unsupported_claims:
                        txt = str(claim).strip()
                        if txt:
                            bucket["unsupported_claims"].add(txt)
                if isinstance(maps, list):
                    for m in maps:
                        if not isinstance(m, dict):
                            continue
                        mapped_topic = self._to_evidence_usage_rule_topic(self._norm_topic(m.get("candidate_rule_topic", "")))
                        if mapped_topic != evidence_topic_name:
                            continue
                        rid = str(m.get("region_id", "")).strip()
                        if rid:
                            bucket["regions"].add(rid)

        for idx, (topic_name, stat) in enumerate(
            sorted(evidence_topic_bucket.items(), key=lambda x: (-int(x[1]["count"]), x[0])),
            start=1,
        ):
            count = int(stat["count"])
            source_regions = sorted(set(stat.get("regions", set())))
            unsupported = sorted(set(stat.get("unsupported_claims", set())))
            merged_topics.append(topic_name)
            promotable, reasons = self._judge_promotable_topic(
                topic_name=topic_name,
                rule_category="evidence_usage",
                support_count=count,
                source_regions=list(source_regions),
                unsupported_claims=list(unsupported),
            )
            topic_row = {
                "topic": topic_name,
                "rule_category": "evidence_usage",
                "rule_family": "caution",
                "candidate_value_score": self._candidate_value_score_from_text(topic_name),
                "support_count": count,
                "source_regions": list(source_regions),
                "unsupported_claims": list(unsupported),
            }
            if promotable:
                promotable_rule_topics.append(topic_row)
                topic_id = f"E{idx:03d}"
                evidence_usage_rule_drafts.append(
                    self._topic_to_evidence_usage_shadow_rule(
                        topic_id=topic_id,
                        topic_name=topic_name,
                        support_count=count,
                        source_regions=list(source_regions),
                        unsupported_claims=list(unsupported),
                    )
                )
                needs_human_review.append(topic_id)
            else:
                topic_row["non_promotable_reasons"] = reasons
                intermediate_topics.append(topic_row)
                rejected_topics.append(topic_name)

        merged_topics = sorted(set(merged_topics))
        rejected_topics = sorted(set(rejected_topics))

        fallback = {
            "mapped_to_existing": mapped_to_existing,
            "merged_topics": merged_topics,
            "intermediate_topics": intermediate_topics,
            "promotable_rule_topics": promotable_rule_topics,
            "shadow_rule_drafts": shadow_rule_drafts,
            "evidence_usage_rule_drafts": evidence_usage_rule_drafts,
            "rejected_topics": rejected_topics,
            "needs_human_review": needs_human_review,
        }
        if self.cfg.mode != "api" or not self.cfg.model_name:
            return self._sanitize_draft_lists(fallback)

        exemplars = self._pick_rulebank_exemplars(rule_bank_rules, max_items=5)
        prompt = """You are a curator for reflector outputs in chest X-ray reporting.
Given reflections and rule_bank rules, do:
1) aggregate mapped existing rules
2) deduplicate and merge missing_rule_topics
3) produce conservative shadow_rule_drafts for high-frequency topics
Return JSON only with keys:
mapped_to_existing, merged_topics, intermediate_topics, promotable_rule_topics,
shadow_rule_drafts, evidence_usage_rule_drafts, rejected_topics, needs_human_review
Do not output markdown.

New rule quality constraints:
- Propose only rules similar in specificity, actionability, and expected utility to the exemplars.
- Prefer content-improving rules over caution-only rules.
- Avoid abstract caution-only drafts unless they are strongly supported and highly specific.
- Every draft must include explicit trigger, DO, and DONT with concrete clinical/reporting actions."""
        payload = {
            "reflections": reflections,
            "rule_bank_rules": [r.to_dict() for r in rule_bank_rules],
            "rulebank_exemplars": exemplars,
            "fallback": fallback,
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
            out = self._call_api(req)
            data = out if isinstance(out, dict) else parse_json_object(str(out))
            if not isinstance(data, dict):
                return fallback
            for key in (
                "mapped_to_existing",
                "merged_topics",
                "intermediate_topics",
                "promotable_rule_topics",
                "shadow_rule_drafts",
                "evidence_usage_rule_drafts",
                "rejected_topics",
                "needs_human_review",
            ):
                if not isinstance(data.get(key, []), list):
                    data[key] = fallback[key]
            return self._sanitize_draft_lists(data)
        except Exception:
            return self._sanitize_draft_lists(fallback)

    def curate_from_codex(self, *, current_codex: List[Dict], candidate_rules: List[Dict]) -> Dict:
        fallback = {
            "updated_codex": current_codex,
            "curator_stats": {
                "added": 0,
                "merged": 0,
                "refined": 0,
                "shadowed": 0,
                "activated": 0,
                "rejected_trivial": 0,
                "rejected_style_only": 0,
                "rejected_case_specific": 0,
                "deprecated": 0,
            },
        }
        if self.cfg.mode != "api" or not self.cfg.model_name:
            return fallback

        prompt = """You are a rules curator AI for chest X-ray report generation.

You are given:
- candidate rules proposed by the reflector
- the current codex

Your task:
Update the codex conservatively and improve rule quality.

Core principles:
1. Prefer fewer, stronger, more generalizable rules.
2. Reject trivial rules that merely restate the target output.
3. Prefer decision-boundary rules over outcome rules.
4. Merge overlapping rules whenever possible.
5. New rules should usually enter as shadow unless confidence and generality are clearly high.

Return strict JSON only with keys: updated_codex, curator_stats."""
        req = {
            "model": self.cfg.model_name,
            "messages": [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"candidate_rules": candidate_rules, "current_codex": current_codex},
                        ensure_ascii=False,
                    ),
                },
            ],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "stream": False,
        }
        try:
            out = self._call_api(req)
            data = out if isinstance(out, dict) else parse_json_object(str(out))
            if not isinstance(data.get("updated_codex", []), list):
                data["updated_codex"] = current_codex
            if not isinstance(data.get("curator_stats", {}), dict):
                data["curator_stats"] = fallback["curator_stats"]
            return data
        except Exception:
            return fallback



