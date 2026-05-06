from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import tempfile
import json
from pathlib import Path
from typing import Any, Dict, List, Set

from mace.codex_store import ClinicalCodex
from mace.radeval_metrics import compute_radeval_scores
from mace.schema import CaseSample, Rule, utc_now_iso


def _norm_topic(topic: str) -> str:
    return "_".join([x for x in "".join(ch if ch.isalnum() else "_" for ch in str(topic).lower()).split("_") if x])


def _topic_cues(target_topic: str) -> Set[str]:
    cue_map: Dict[str, Set[str]] = {
        "laterality_consistency": {"left", "right", "laterality", "bilateral", "side"},
        "device_or_tube_omission": {"device", "tube", "line", "picc", "catheter", "lead", "enteric", "et tube"},
        "normal_template_overuse": {
            "normal",
            "no acute",
            "no active",
            "no focal consolidation",
            "no pleural effusion",
            "no pneumothorax",
            "supported abnormality",
            "conflicting evidence",
        },
        "pleural_underreporting": {"pleural", "effusion", "pneumothorax", "costophrenic", "cpa", "hydropneumothorax"},
        "interval_change_loss": {"interval", "new", "improved", "resolved", "unchanged", "comparison", "prior"},
        "severity_modifier_loss": {"mild", "moderate", "severe", "extent", "slight", "marked", "worsening"},
        "postoperative_or_chronic_loss": {"postoperative", "postsurgical", "sternotomy", "cabg", "prosthesis", "chronic", "scarring"},
        "focal_opacity_underreporting": {"opacity", "airspace", "consolidation", "focal", "infiltrate", "parenchymal"},
    }
    return set(cue_map.get(str(target_topic or "").strip().lower(), set()))


def _sample_text_blobs(sample: CaseSample) -> Dict[str, str]:
    cands = " ".join(str(x).lower() for x in (sample.context.finding_candidates or []))
    regions = " ".join(str(x).lower() for x in (sample.context.visible_regions or []))
    context_ref = str(getattr(sample.context, "ref_report", "") or "")
    ref_text = " ".join(
        [
            str(sample.ref_report or "").lower(),
            context_ref.lower(),
        ]
    )
    try:
        struct_text = json.dumps(sample.structured_input or {}, ensure_ascii=False).lower()
    except Exception:
        struct_text = str(sample.structured_input or "").lower()
    merged = " ".join([cands, regions, ref_text, struct_text]).strip()
    return {
        "cands": cands,
        "regions": regions,
        "ref": ref_text,
        "structured": struct_text,
        "merged": merged,
    }


@dataclass
class CodexUpdaterConfig:
    promote_shadow_min_support: int = 5
    strengthen_min_violations: int = 5
    defer_low_support_threshold: int = 2
    max_active_rules: int = 6
    validation_subset_size: int = 20
    validation_stage1_size: int = 5
    max_validation_candidates: int = 0  # 0 means unlimited
    validation_min_gain_chexbert_all_micro_f1: float = 0.0
    validation_min_gain_radgraph_simple: float = 0.0
    validation_min_gain_green: float = 0.0
    validation_enable_green: bool = False
    validation_require_any_positive: bool = True
    validation_single_stage: bool = False
    max_new_active_rules_per_round: int = 0  # 0 means unlimited
    # Stage2 softer acceptance knobs for novel/shadow candidates.
    validation_stage2_shadow_noise_tolerance: float = 0.005
    validation_stage2_shadow_core_chex_min_gain: float = 0.001
    validation_stage2_shadow_hard_fail_radgraph: float = -0.03
    validation_stage2_shadow_hard_fail_green: float = -0.03
    validation_stage2_shadow_defer_primary_gain_min: float = -0.002
    validation_stage2_prototype_noise_tolerance: float = 0.008
    validation_stage2_prototype_core_chex_min_gain: float = 0.0005
    validation_stage2_prototype_hard_fail_radgraph: float = -0.04
    validation_stage2_prototype_hard_fail_green: float = -0.04
    validation_stage2_prototype_defer_primary_gain_min: float = -0.001
    prototype_promote_min_support: int = 4
    prototype_keep_shadow_min_rounds: int = 2
    existing_rule_revision_min_support: int = 2
    existing_rule_priority_boost_step: float = 0.03
    existing_rule_priority_max: float = 0.95
    # Use RadGraph sharding in validation to reduce OOM risk on larger subsets.
    validation_radgraph_shards: int = 4


class CodexUpdater:
    def __init__(self, cfg: CodexUpdaterConfig | None = None):
        self.cfg = cfg or CodexUpdaterConfig()

    @staticmethod
    def _high_value_topics() -> Set[str]:
        return {
            "underreporting_subtle_abnormality",
            "pneumothorax_reporting",
            "preserve_supported_device_and_tube_findings",
            "preserve_supported_interval_change_language",
            "report_supported_pleural_findings_conservatively",
            "report_supported_focal_lung_opacity_conservatively",
            "report_supported_parenchymal_and_congestive_findings",
            "avoid_undercalling_cardiomediastinal_findings",
            "avoid_laterality_or_location_inconsistency",
            "avoid_definitive_normal_when_evidence_is_conflicting",
            "avoid_definitive_normal_when_supported_abnormality_exists",
            "preserve_supported_postoperative_or_chronic_findings",
            "preserve_supported_severity_modifiers",
        }

    @classmethod
    def _is_high_value_topic(cls, topic: str, text: str = "") -> bool:
        t = str(topic or "").strip().lower()
        blob = f"{t} {str(text or '').strip().lower()}"
        return any(x in blob for x in cls._high_value_topics())

    @staticmethod
    def _safe_float(v: Any) -> float:
        try:
            return float(v)
        except Exception:
            return 0.0

    @staticmethod
    def _safe_int(v: Any) -> int:
        try:
            return int(v)
        except Exception:
            return 0

    def decide_to_promote(
        self,
        *,
        curator_output: Dict[str, Any],
        current_codex: List[Dict[str, Any]],
        rule_bank: List[Dict[str, Any]],
    ) -> Dict[str, List[str]]:
        codex_ids: Set[str] = {str(r.get("rule_id", "")) for r in current_codex}
        bank_by_id = {str(r.get("rule_id", "")): r for r in rule_bank}

        promote_existing_rule_ids: List[str] = []
        for row in curator_output.get("mapped_to_existing", []) or []:
            if not isinstance(row, dict):
                continue
            rid = str(row.get("rule_id", "")).strip()
            if not rid:
                continue
            if rid in codex_ids:
                continue
            match_count = int(row.get("match_count", 0))
            violation_count = int(row.get("violation_count", 0))
            if max(match_count, violation_count) >= self.cfg.promote_shadow_min_support and rid in bank_by_id:
                promote_existing_rule_ids.append(rid)

        promote_shadow_rule_ids: List[str] = []
        for row in curator_output.get("shadow_rule_drafts", []) or []:
            if not isinstance(row, dict):
                continue
            rid = str(row.get("rule_id", "")).strip()
            support = int(row.get("support_count", 0))
            if rid and support >= self.cfg.promote_shadow_min_support:
                promote_shadow_rule_ids.append(rid)

        promote_evidence_usage_rule_ids: List[str] = []
        for row in curator_output.get("evidence_usage_rule_drafts", []) or []:
            if not isinstance(row, dict):
                continue
            rid = str(row.get("rule_id", "")).strip()
            support = int(row.get("support_count", 0))
            # Evidence-usage (mostly caution) should be slightly stricter than content shadow.
            min_support = max(self.cfg.promote_shadow_min_support, 6)
            if rid and support >= min_support:
                promote_evidence_usage_rule_ids.append(rid)

        return {
            "promote_existing_rule_ids": sorted(set(promote_existing_rule_ids)),
            "promote_shadow_rule_ids": sorted(set(promote_shadow_rule_ids)),
            "promote_evidence_usage_rule_ids": sorted(set(promote_evidence_usage_rule_ids)),
        }

    def decide_to_strengthen(
        self,
        *,
        curator_output: Dict[str, Any],
        current_codex: List[Dict[str, Any]],
    ) -> Dict[str, List[str]]:
        codex_ids: Set[str] = {str(r.get("rule_id", "")) for r in current_codex}
        rules_to_strengthen: List[str] = []
        rules_to_defer: List[str] = []
        for row in curator_output.get("mapped_to_existing", []) or []:
            if not isinstance(row, dict):
                continue
            rid = str(row.get("rule_id", "")).strip()
            if not rid or rid not in codex_ids:
                continue
            violations = int(row.get("violation_count", 0))
            matches = int(row.get("match_count", 0))
            if violations >= self.cfg.strengthen_min_violations:
                rules_to_strengthen.append(rid)
            elif matches <= self.cfg.defer_low_support_threshold:
                rules_to_defer.append(rid)
        for row in curator_output.get("existing_rule_revision_candidates", []) or []:
            if not isinstance(row, dict):
                continue
            src = str(row.get("matched_rule_source", "codex")).strip().lower()
            if src not in {"codex", "mixed", ""}:
                continue
            rid = str(row.get("rule_id", "")).strip()
            if not rid or rid not in codex_ids:
                continue
            support = int(row.get("support_count", 0) or 0)
            if support >= int(self.cfg.existing_rule_revision_min_support):
                rules_to_strengthen.append(rid)
        return {
            "rules_to_strengthen": sorted(set(rules_to_strengthen)),
            "rules_to_defer": sorted(set(rules_to_defer)),
        }

    def _compute_metrics(self, refs: List[str], hyps: List[str]) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        if len(refs) != len(hyps) or not refs:
            return metrics
        try:
            with tempfile.TemporaryDirectory(prefix="mace_codex_updater_") as tmp:
                score = compute_radeval_scores(
                    refs,
                    hyps,
                    output_dir=Path(tmp) / "radeval_outputs",
                    enable_chexbert=True,
                    enable_radgraph=True,
                    enable_green=bool(self.cfg.validation_enable_green),
                    run_combined=False,
                    radgraph_shards=int(max(1, int(self.cfg.validation_radgraph_shards))),
                )
            score_metrics = score.get("metrics", {}) if isinstance(score.get("metrics", {}), dict) else {}
            score_success = bool(score.get("success", False))
            score_warnings = list(score.get("warnings", []) or []) if isinstance(score.get("warnings", []), list) else []
        except Exception as exc:
            print(
                "[MACE-CODEX-UPDATER][METRICS-WARN] "
                f"compute_radeval_scores failed: {type(exc).__name__}: {exc}"
            )
            score_metrics = {}
            score_success = False
            score_warnings = []
            metrics["metric_compute_failed"] = 1.0
        metrics["f1chexbert_all_micro_f1"] = float(score_metrics.get("f1chexbert_all_micro_f1", 0.0) or 0.0)
        metrics["radgraph_partial"] = float(score_metrics.get("radgraph_partial", 0.0) or 0.0)
        metrics["green"] = float(score_metrics.get("green", 0.0) or 0.0)
        if "radgraph_partial" not in score_metrics:
            metrics["radgraph_missing"] = 1.0
            print(
                "[MACE-CODEX-UPDATER][METRICS-WARN] RadGraph missing in returned metrics; "
                "defaulted to 0.0"
            )
        if (not score_success) and any("radgraph" in str(w).lower() for w in score_warnings):
            metrics["radgraph_unavailable"] = 1.0
        if ("green" not in score_metrics) and (metrics.get("metric_compute_failed", 0.0) <= 0.0):
            print(
                "[MACE-CODEX-UPDATER][METRICS-WARN] GREEN missing in returned metrics; "
                "defaulted to 0.0"
            )
            metrics["green_missing"] = 1.0
        return metrics

    @staticmethod
    def _report_distribution_stats(hyps: List[str]) -> Dict[str, float]:
        texts = [str(x or "").strip() for x in hyps]
        n = len(texts)
        if n <= 0:
            return {"top1_report_frequency": 0.0, "unique_report_ratio": 0.0}
        cnt = Counter(texts)
        top1 = max(cnt.values()) / float(n)
        uniq = len(cnt) / float(n)
        return {
            "top1_report_frequency": float(top1),
            "unique_report_ratio": float(uniq),
        }

    def _primary_gain(self, baseline_metrics: Dict[str, float], trial_metrics: Dict[str, float]) -> float:
        chex_gain = float(
            trial_metrics.get("f1chexbert_all_micro_f1", 0.0) - baseline_metrics.get("f1chexbert_all_micro_f1", 0.0)
        )
        rad_gain = float(trial_metrics.get("radgraph_partial", 0.0) - baseline_metrics.get("radgraph_partial", 0.0))
        green_gain = float(trial_metrics.get("green", 0.0) - baseline_metrics.get("green", 0.0))
        return (chex_gain + rad_gain + green_gain) / 3.0

    @staticmethod
    def _target_topic_from_candidate(candidate_rule: Dict[str, Any]) -> str:
        txt = " ".join(
            [
                str(candidate_rule.get("subtype", "")),
                str(candidate_rule.get("title", "")),
                str(candidate_rule.get("topic", "")),
                str(candidate_rule.get("prototype_topic_family", "")),
                str((candidate_rule.get("instruction", {}) or {}).get("summary", "")),
                str((candidate_rule.get("instruction", {}) or {}).get("template_hint", "")),
            ]
        ).lower()
        # Prefer specific finding families before broad "normal conflict" routing.
        if any(x in txt for x in ("pleural", "effusion", "pneumothorax", "costophrenic", "cpa")):
            return "pleural_underreporting"
        if any(x in txt for x in ("device", "tube", "line", "picc", "enteric", "catheter", "lead")):
            return "device_or_tube_omission"
        if any(x in txt for x in ("opacity", "airspace", "consolidation", "focal")):
            return "focal_opacity_underreporting"
        if "laterality" in txt or "left" in txt or "right" in txt:
            return "laterality_consistency"
        if "normal" in txt and any(x in txt for x in ("conflict", "abnormal", "definitive")):
            return "normal_template_overuse"
        if any(x in txt for x in ("interval", "improved", "resolved", "unchanged", "new")):
            return "interval_change_loss"
        if any(x in txt for x in ("severity", "mild", "moderate", "severe", "extent")):
            return "severity_modifier_loss"
        if any(x in txt for x in ("postoperative", "postsurgical", "sternotomy", "cabg", "prosthesis", "chronic")):
            return "postoperative_or_chronic_loss"
        return "generic_topic_error"

    @classmethod
    def _targeted_case_filter(
        cls,
        samples: List[CaseSample],
        target_topic: str,
        max_cases: int = 12,
        candidate_rule: Dict[str, Any] | None = None,
    ) -> List[CaseSample]:
        scored: List[tuple[int, int, CaseSample]] = []
        cues = _topic_cues(target_topic)
        cand_blob = " ".join(
            [
                str((candidate_rule or {}).get("topic", "")),
                str((candidate_rule or {}).get("subtype", "")),
                str((candidate_rule or {}).get("title", "")),
                str((candidate_rule or {}).get("prototype_topic_family", "")),
                str(((candidate_rule or {}).get("instruction", {}) or {}).get("summary", "")),
                " ".join(str(x) for x in (((candidate_rule or {}).get("instruction", {}) or {}).get("do", []) or [])),
                " ".join(str(x) for x in ((candidate_rule or {}).get("DO", []) or [])),
                " ".join(str(x) for x in ((candidate_rule or {}).get("DONT", []) or [])),
            ]
        ).lower()
        candidate_cues = {x for x in cues if x in cand_blob}
        if not candidate_cues:
            candidate_cues = cues
        abnormal_ref_cues = {
            "opacity",
            "airspace",
            "effusion",
            "pneumothorax",
            "atelect",
            "edema",
            "cardiomegaly",
            "consolidation",
            "infiltrate",
            "device",
            "tube",
            "line",
        }
        normal_phrases = {
            "no acute cardiopulmonary abnormality",
            "normal chest",
            "no active cardiopulmonary disease",
            "no focal consolidation",
            "no pleural effusion",
            "no pneumothorax",
        }
        for idx, s in enumerate(samples or []):
            blobs = _sample_text_blobs(s)
            cands = blobs["cands"]
            ref_blob = blobs["ref"]
            struct_blob = blobs["structured"]
            merged = blobs["merged"]
            has_sparse_meta = not bool(cands.strip()) and (not bool(getattr(s.context, "has_prior", False))) and (
                not bool(getattr(s.context, "device_present", False))
            )
            score = 0
            for cue in candidate_cues:
                if cue and cue in cands:
                    score += 3
                elif cue and (cue in ref_blob or cue in struct_blob):
                    score += 1
            if target_topic == "laterality_consistency":
                if any(x in merged for x in ("left", "right", "laterality", "bilateral")):
                    score += 2
            elif target_topic == "device_or_tube_omission":
                if bool(getattr(s.context, "device_present", False)):
                    score += 4
                if any(x in merged for x in ("device", "tube", "line", "catheter", "picc", "lead")):
                    score += 2
            elif target_topic == "normal_template_overuse":
                if any(x in ref_blob for x in abnormal_ref_cues):
                    score += 2
                if any(x in merged for x in normal_phrases):
                    score += 1
                if has_sparse_meta and str(ref_blob).strip():
                    score += 1
            elif target_topic == "pleural_underreporting":
                if any(x in merged for x in ("pleural", "effusion", "pneumothorax", "costophrenic", "cpa")):
                    score += 3
            elif target_topic == "interval_change_loss":
                if bool(getattr(s.context, "has_prior", False)):
                    score += 4
                if any(x in merged for x in ("interval", "new", "improved", "resolved", "unchanged", "prior")):
                    score += 2
            elif target_topic == "severity_modifier_loss":
                if any(x in merged for x in ("mild", "moderate", "severe", "extent", "worsening")):
                    score += 2
                if any(x in merged for x in ("edema", "effusion", "opacity", "cardiomegaly", "enlarg")):
                    score += 1
            elif target_topic == "postoperative_or_chronic_loss":
                if any(x in merged for x in ("sternotomy", "cabg", "prosthesis", "chronic", "scarring", "healed")):
                    score += 3
            elif target_topic == "focal_opacity_underreporting":
                if any(x in merged for x in ("opacity", "airspace", "consolidation", "focal", "infiltrate")):
                    score += 3
            else:
                if str(merged).strip():
                    score += 1
            if score > 0:
                scored.append((int(score), int(idx), s))
        if not scored and samples:
            # Last-resort fallback: avoid empty targeted subset when metadata is sparse.
            return list(samples[: max(0, int(max_cases))])
        scored = sorted(scored, key=lambda x: (x[0], -x[1]), reverse=True)
        picked = [s for _, _, s in scored[: max(0, int(max_cases))]]
        return picked

    @staticmethod
    def _targeted_error_count(*, target_topic: str, sample: CaseSample, report: str) -> int:
        rep = str(report or "").lower()
        blobs = _sample_text_blobs(sample)
        cands = blobs["cands"]
        ref_blob = blobs["ref"]
        struct_blob = blobs["structured"]
        source_blob = " ".join([cands, ref_blob, struct_blob]).strip()
        err = 0
        if target_topic == "laterality_consistency":
            has_left = "left" in source_blob
            has_right = "right" in source_blob
            rep_left = "left" in rep
            rep_right = "right" in rep
            if has_left and (rep_right and not rep_left):
                err += 1
            if has_right and (rep_left and not rep_right):
                err += 1
        elif target_topic == "device_or_tube_omission":
            need = bool(getattr(sample.context, "device_present", False)) or any(
                x in source_blob for x in ("device", "tube", "line", "picc", "catheter", "pacer", "lead")
            )
            has = any(x in rep for x in ("device", "tube", "line", "picc", "catheter", "pacer", "lead"))
            if need and not has:
                err += 1
        elif target_topic == "normal_template_overuse":
            need_abn = any(
                x in source_blob
                for x in ("opacity", "airspace", "effusion", "pneumothorax", "atelect", "edema", "cardiomegaly", "device", "tube", "line")
            )
            over_normal = any(
                x in rep
                for x in ("no acute cardiopulmonary abnormality", "normal chest", "no active cardiopulmonary disease")
            )
            if need_abn and over_normal:
                err += 1
        elif target_topic == "pleural_underreporting":
            need = any(x in source_blob for x in ("pleural", "effusion", "pneumothorax", "cpa", "costophrenic"))
            has = any(x in rep for x in ("pleural", "effusion", "pneumothorax", "costophrenic"))
            over_exclude = any(x in rep for x in ("no pleural effusion", "no pneumothorax"))
            if need and (not has or over_exclude):
                err += 1
        elif target_topic == "focal_opacity_underreporting":
            need = any(x in source_blob for x in ("opacity", "airspace", "consolidation", "focal", "infiltrate"))
            has = any(x in rep for x in ("opacity", "airspace", "consolidation", "infiltrate"))
            over_upgrade = ("pneumonia" in rep) and ("pneumonia" not in source_blob)
            if need and (not has or over_upgrade):
                err += 1
        return int(err)

    @staticmethod
    def _multi_round_candidate_score(
        *,
        candidate_value_score: float,
        support_count: int,
        candidate_dims: Dict[str, Any],
        state_row: Dict[str, Any],
    ) -> float:
        dims = candidate_dims if isinstance(candidate_dims, dict) else {}
        clinical = float(dims.get("clinical_value_score", 0.0))
        actionability = float(dims.get("actionability_score", 0.0))
        stability = float(dims.get("stability_prior_score", 0.0))
        cumulative_support = float(CodexUpdater._safe_int((state_row or {}).get("cumulative_support", 0)))
        gain_mean = float(CodexUpdater._safe_float((state_row or {}).get("cumulative_primary_gain_mean", 0.0)))
        soft_accept = float(CodexUpdater._safe_int((state_row or {}).get("soft_accept_count", 0)))
        soft_defer = float(CodexUpdater._safe_int((state_row or {}).get("soft_defer_count", 0)))
        state_name = str((state_row or {}).get("current_state", "")).strip().lower()
        state_bonus = 0.0
        if state_name == "shadow_promotion_ready":
            state_bonus += 2.5
        elif state_name == "shadow_high_value_hold":
            state_bonus += 1.6
        elif state_name == "shadow_tracking":
            state_bonus += 0.4
        elif state_name == "shadow_retired":
            state_bonus -= 2.0
        if bool((state_row or {}).get("template_revision_needed", False)):
            state_bonus += 0.4
        score = (
            0.8 * float(candidate_value_score)
            + 0.7 * clinical
            + 0.4 * actionability
            + 0.3 * stability
            + 0.25 * float(support_count)
            + 0.20 * cumulative_support
            + 2.5 * gain_mean
            + 0.6 * soft_accept
            + 0.3 * soft_defer
            + state_bonus
        )
        return float(score)

    def _targeted_validation_snapshot(
        self,
        *,
        candidate_rule: Dict[str, Any],
        current_codex: List[Dict[str, Any]],
        samples: List[CaseSample],
        generator: Any,
    ) -> Dict[str, Any]:
        target_topic = self._target_topic_from_candidate(candidate_rule)
        subset = self._targeted_case_filter(
            samples,
            target_topic=target_topic,
            max_cases=12,
            candidate_rule=candidate_rule,
        )
        if not subset:
            return {
                "target_topic": target_topic,
                "targeted_triggered_cases": 0,
                "targeted_error_reduction": 0.0,
                "targeted_success_rate": 0.0,
                "targeted_decision_support": "insufficient_triggered_cases",
            }
        base_rules = [Rule.from_dict(self._coerce_rule_schema(r)) for r in current_codex if isinstance(r, dict)]
        trial_rules = list(base_rules)
        trial_rules.append(Rule.from_dict(self._coerce_rule_schema(candidate_rule)))
        base_refs: List[str] = []
        base_hyps: List[str] = []
        trial_refs: List[str] = []
        trial_hyps: List[str] = []
        targeted_error_before = 0
        targeted_error_after = 0
        for s in subset:
            out_base = generator.generate_from_codex(sample=s, selected_rules=base_rules)
            out_trial = generator.generate_from_codex(sample=s, selected_rules=trial_rules)
            rep_base = " ".join(str(out_base.get("pred_report", "")).split())
            rep_trial = " ".join(str(out_trial.get("pred_report", "")).split())
            ref = " ".join(str(s.ref_report or "").split())
            base_refs.append(ref)
            base_hyps.append(rep_base)
            trial_refs.append(ref)
            trial_hyps.append(rep_trial)
            targeted_error_before += self._targeted_error_count(target_topic=target_topic, sample=s, report=rep_base)
            targeted_error_after += self._targeted_error_count(target_topic=target_topic, sample=s, report=rep_trial)
        base_metrics = self._compute_metrics(base_refs, base_hyps)
        base_metrics.update(self._report_distribution_stats(base_hyps))
        trial_metrics = self._compute_metrics(trial_refs, trial_hyps)
        trial_metrics.update(self._report_distribution_stats(trial_hyps))
        primary_gain = self._primary_gain(base_metrics, trial_metrics)
        chex_gain = float(trial_metrics.get("f1chexbert_all_micro_f1", 0.0) - base_metrics.get("f1chexbert_all_micro_f1", 0.0))
        rad_gain = float(trial_metrics.get("radgraph_partial", 0.0) - base_metrics.get("radgraph_partial", 0.0))
        green_gain = float(trial_metrics.get("green", 0.0) - base_metrics.get("green", 0.0))
        err_reduction = float(targeted_error_before - targeted_error_after)
        denom = max(1, int(targeted_error_before))
        success_rate = float(max(0.0, min(1.0, err_reduction / float(denom))))
        if targeted_error_before <= 0:
            success_rate = 1.0 if primary_gain > 0 else (0.5 if abs(primary_gain) <= 1e-4 else 0.0)
        support_tag = "neutral"
        if (err_reduction > 0.0) or (primary_gain > 0.001 and (chex_gain >= -0.002 and rad_gain >= -0.002 and green_gain >= -0.002)):
            support_tag = "positive"
        elif (err_reduction < 0.0) or (primary_gain < -0.005):
            support_tag = "negative"
        return {
            "target_topic": target_topic,
            "targeted_triggered_cases": len(subset),
            "targeted_error_count_before": int(targeted_error_before),
            "targeted_error_count_after": int(targeted_error_after),
            "targeted_error_reduction": float(err_reduction),
            "targeted_success_rate": float(success_rate),
            "targeted_metric_gain": {
                "f1chexbert_all_micro_f1_gain": chex_gain,
                "radgraph_partial_gain": rad_gain,
                "green_gain": green_gain,
            },
            "targeted_decision_support": support_tag,
        }

    @staticmethod
    def _classify_decision(*, accepted: bool, soft_used: bool, soft_defer: bool, candidate_source: str, acceptance: Dict[str, Any]) -> tuple[str, str]:
        if accepted:
            if soft_used:
                return "soft_accept", "accepted_soft_shadow"
            return "hard_accept", "accepted_hard_floor"
        if soft_defer:
            source = str(candidate_source or "").strip().lower()
            if source in {"shadow", "evidence_usage", "novel", "prototype"}:
                return "defer_keep_shadow", "deferred_shadow_near_zero_gain"
            return "defer_keep_shadow", "deferred_high_value_but_noisy"
        green_gain = float(acceptance.get("green_gain", 0.0))
        rad_gain = float(acceptance.get("radgraph_partial_gain", 0.0))
        meets_floor = bool(acceptance.get("meets_floor", False))
        if green_gain < -0.03:
            return "hard_reject", "rejected_hard_fail_green"
        if rad_gain < -0.03:
            return "hard_reject", "rejected_hard_fail_radgraph"
        if not meets_floor:
            return "hard_reject", "rejected_metric_floor"
        return "hard_reject", "rejected_low_support_multi_round"

    def _evaluate_with_rules(
        self,
        *,
        rules: List[Rule],
        samples: List[CaseSample],
        generator: Any,
    ) -> Dict[str, float]:
        refs: List[str] = []
        hyps: List[str] = []
        for sample in samples:
            out = generator.generate_from_codex(sample=sample, selected_rules=rules)
            pred = " ".join(str(out.get("pred_report", "")).split())
            refs.append(" ".join(str(sample.ref_report or "").split()))
            hyps.append(pred)
        metrics = self._compute_metrics(refs, hyps)
        metrics.update(self._report_distribution_stats(hyps))
        return metrics

    def validate_candidate_rule(
        self,
        *,
        candidate_rule: Dict[str, Any],
        current_codex: List[Dict[str, Any]],
        samples: List[CaseSample],
        generator: Any,
        evaluator: Any | None = None,
        baseline_metrics: Dict[str, float] | None = None,
        candidate_source: str = "existing",
        validation_stage: str = "stage1",
    ) -> Dict[str, Any]:
        base_rules = [Rule.from_dict(self._coerce_rule_schema(r)) for r in current_codex if isinstance(r, dict)]
        trial_rules = list(base_rules)
        trial_rules.append(Rule.from_dict(self._coerce_rule_schema(candidate_rule)))

        if evaluator is None:
            eval_fn = self._evaluate_with_rules
        else:
            eval_fn = evaluator

        base = baseline_metrics or eval_fn(rules=base_rules, samples=samples, generator=generator)
        trial = eval_fn(rules=trial_rules, samples=samples, generator=generator)

        metric_gain = {k: float(trial.get(k, 0.0) - base.get(k, 0.0)) for k in set(base.keys()) | set(trial.keys())}
        primary_gain = self._primary_gain(base, trial)
        chex_gain = float(metric_gain.get("f1chexbert_all_micro_f1", 0.0))
        rad_gain = float(metric_gain.get("radgraph_partial", 0.0))
        green_gain = float(metric_gain.get("green", 0.0))
        base_rad_ok = (
            float(base.get("radgraph_missing", 0.0) or 0.0) <= 0.0
            and float(base.get("radgraph_unavailable", 0.0) or 0.0) <= 0.0
        )
        trial_rad_ok = (
            float(trial.get("radgraph_missing", 0.0) or 0.0) <= 0.0
            and float(trial.get("radgraph_unavailable", 0.0) or 0.0) <= 0.0
        )
        radgraph_available = bool(base_rad_ok and trial_rad_ok)
        rad_meets_floor = (
            rad_gain >= float(self.cfg.validation_min_gain_radgraph_simple)
            if radgraph_available
            else True
        )
        meets_floor = (
            chex_gain >= float(self.cfg.validation_min_gain_chexbert_all_micro_f1)
            and rad_meets_floor
            and green_gain >= float(self.cfg.validation_min_gain_green)
        )
        has_positive = bool(chex_gain > 0.0 or green_gain > 0.0 or (radgraph_available and rad_gain > 0.0))
        accepted = bool(meets_floor and (has_positive or not bool(self.cfg.validation_require_any_positive)))
        soft_rule_used = False
        soft_defer_shadow = False
        targeted_validation = self._targeted_validation_snapshot(
            candidate_rule=candidate_rule,
            current_codex=current_codex,
            samples=samples,
            generator=generator,
        )

        source_n = str(candidate_source or "").strip().lower()
        stage_n = str(validation_stage or "").strip().lower()
        is_shadow_like = source_n in {"shadow", "evidence_usage", "novel", "prototype"}
        if (not accepted) and is_shadow_like:
            if source_n == "prototype":
                tol = float(self.cfg.validation_stage2_prototype_noise_tolerance)
                core_min = max(
                    float(self.cfg.validation_min_gain_chexbert_all_micro_f1),
                    float(self.cfg.validation_stage2_prototype_core_chex_min_gain),
                )
                hard_fail_rad = float(self.cfg.validation_stage2_prototype_hard_fail_radgraph)
                hard_fail_green = float(self.cfg.validation_stage2_prototype_hard_fail_green)
                defer_primary_min = float(self.cfg.validation_stage2_prototype_defer_primary_gain_min)
            else:
                tol = float(self.cfg.validation_stage2_shadow_noise_tolerance)
                core_min = max(
                    float(self.cfg.validation_min_gain_chexbert_all_micro_f1),
                    float(self.cfg.validation_stage2_shadow_core_chex_min_gain),
                )
                hard_fail_rad = float(self.cfg.validation_stage2_shadow_hard_fail_radgraph)
                hard_fail_green = float(self.cfg.validation_stage2_shadow_hard_fail_green)
                defer_primary_min = float(self.cfg.validation_stage2_shadow_defer_primary_gain_min)
            soft_meets_floor = (
                chex_gain >= core_min
                and (
                    (rad_gain >= float(self.cfg.validation_min_gain_radgraph_simple) - tol)
                    if radgraph_available
                    else True
                )
                and green_gain >= float(self.cfg.validation_min_gain_green) - tol
            )
            no_catastrophic = (
                (
                    rad_gain >= hard_fail_rad
                    if radgraph_available
                    else True
                )
                and green_gain >= hard_fail_green
            )
            if soft_meets_floor and no_catastrophic:
                accepted = True
                soft_rule_used = True
            elif (
                float(primary_gain) >= defer_primary_min
                and no_catastrophic
            ):
                soft_defer_shadow = True
        if (not accepted) and (not soft_defer_shadow) and is_shadow_like:
            targeted_support = str((targeted_validation or {}).get("targeted_decision_support", "")).strip().lower()
            weak_positive = bool(float(primary_gain) > 0.0 or targeted_support == "positive")
            no_hard_fail = bool(green_gain >= -0.04 and (rad_gain >= -0.04 if radgraph_available else True))
            if weak_positive and no_hard_fail:
                soft_defer_shadow = True
        baseline_top1 = float(base.get("top1_report_frequency", 0.0))
        trial_top1 = float(trial.get("top1_report_frequency", 0.0))
        baseline_unique = float(base.get("unique_report_ratio", 0.0))
        trial_unique = float(trial.get("unique_report_ratio", 0.0))
        top1_gain = trial_top1 - baseline_top1
        unique_drop = baseline_unique - trial_unique
        warnings: List[str] = []
        if float(base.get("metric_compute_failed", 0.0) or 0.0) > 0.0:
            warnings.append("baseline_metric_compute_failed")
        if float(trial.get("metric_compute_failed", 0.0) or 0.0) > 0.0:
            warnings.append("trial_metric_compute_failed")
        if float(base.get("green_missing", 0.0) or 0.0) > 0.0:
            warnings.append("baseline_green_missing_defaulted_to_zero")
        if float(trial.get("green_missing", 0.0) or 0.0) > 0.0:
            warnings.append("trial_green_missing_defaulted_to_zero")
        if float(base.get("radgraph_missing", 0.0) or 0.0) > 0.0:
            warnings.append("baseline_radgraph_missing_defaulted_to_zero")
        if float(trial.get("radgraph_missing", 0.0) or 0.0) > 0.0:
            warnings.append("trial_radgraph_missing_defaulted_to_zero")
        if float(base.get("radgraph_unavailable", 0.0) or 0.0) > 0.0:
            warnings.append("baseline_radgraph_unavailable")
        if float(trial.get("radgraph_unavailable", 0.0) or 0.0) > 0.0:
            warnings.append("trial_radgraph_unavailable")
        top1_warn = top1_gain >= max(0.05, 0.2 * max(baseline_top1, 1e-6))
        unique_warn = unique_drop >= max(0.05, 0.2 * max(baseline_unique, 1e-6))
        if top1_warn:
            warnings.append(
                f"top1_report_frequency increased from {baseline_top1:.3f} to {trial_top1:.3f} (delta={top1_gain:.3f})"
            )
        if unique_warn:
            warnings.append(
                f"unique_report_ratio decreased from {baseline_unique:.3f} to {trial_unique:.3f} (delta=-{unique_drop:.3f})"
            )
        acceptance_check = {
            "candidate_source": source_n,
            "validation_stage": stage_n,
            "f1chexbert_all_micro_f1_gain": chex_gain,
            "radgraph_partial_gain": rad_gain,
            "green_gain": green_gain,
            "min_gain_f1chexbert_all_micro_f1": float(self.cfg.validation_min_gain_chexbert_all_micro_f1),
            "min_gain_radgraph_partial": float(self.cfg.validation_min_gain_radgraph_simple),
            "min_gain_green": float(self.cfg.validation_min_gain_green),
            "radgraph_available": bool(radgraph_available),
            "radgraph_skipped_in_floor": bool(not radgraph_available),
            "require_any_positive": bool(self.cfg.validation_require_any_positive),
            "meets_floor": bool(meets_floor),
            "has_positive": bool(has_positive),
            "soft_stage2_shadow_rule_used": bool(soft_rule_used),
            "soft_defer_shadow": bool(soft_defer_shadow),
            "soft_stage2_shadow_noise_tolerance": float(self.cfg.validation_stage2_shadow_noise_tolerance),
            "soft_stage2_shadow_core_chex_min_gain": float(self.cfg.validation_stage2_shadow_core_chex_min_gain),
            "soft_stage2_shadow_hard_fail_radgraph": float(self.cfg.validation_stage2_shadow_hard_fail_radgraph),
            "soft_stage2_shadow_hard_fail_green": float(self.cfg.validation_stage2_shadow_hard_fail_green),
            "soft_stage2_shadow_defer_primary_gain_min": float(self.cfg.validation_stage2_shadow_defer_primary_gain_min),
        }
        decision_type, decision_reason = self._classify_decision(
            accepted=accepted,
            soft_used=bool(soft_rule_used),
            soft_defer=bool(soft_defer_shadow),
            candidate_source=source_n,
            acceptance=acceptance_check,
        )
        cand_dims = self._candidate_score_dimensions(candidate_rule)
        if (not accepted) and (not bool(soft_defer_shadow)):
            if float(cand_dims.get("actionability_score", 0.0)) < 0.2:
                decision_reason = "rejected_low_actionability"
        return {
            "accepted": accepted,
            "baseline_metrics": base,
            "trial_metrics": trial,
            "metric_gain": metric_gain,
            "primary_gain": float(primary_gain),
            "targeted_validation": targeted_validation,
            "candidate_score_dimensions": cand_dims,
            "decision_type": decision_type,
            "decision_reason": decision_reason,
            "warnings": warnings,
            "distribution_shift": {
                "baseline_top1_report_frequency": baseline_top1,
                "trial_top1_report_frequency": trial_top1,
                "baseline_unique_report_ratio": baseline_unique,
                "trial_unique_report_ratio": trial_unique,
                "top1_report_frequency_delta": top1_gain,
                "unique_report_ratio_delta": trial_unique - baseline_unique,
            },
            "acceptance_check": acceptance_check,
        }

    @staticmethod
    def _rule_rank_score(row: Dict[str, Any]) -> tuple[float, int, float]:
        return (
            float(row.get("validation_gain", 0.0)),
            int(row.get("support_count", 0)),
            float(row.get("priority", 0.0)),
        )

    @staticmethod
    def _infer_rule_family(row: Dict[str, Any]) -> str:
        if not isinstance(row, dict):
            return "content"
        instr = row.get("instruction", {}) if isinstance(row.get("instruction", {}), dict) else {}
        fields: List[str] = [
            str(row.get("rule_id", "")),
            str(row.get("rule_type", "")),
            str(row.get("subtype", "")),
            str(row.get("topic", "")),
            str(row.get("title", "")),
            str(instr.get("summary", "")),
            str(instr.get("template_hint", "")),
            " ".join(str(x) for x in (instr.get("do", []) or [])),
            " ".join(str(x) for x in (instr.get("dont", []) or [])),
            " ".join(str(x) for x in (row.get("DO", []) or [])),
            " ".join(str(x) for x in (row.get("DONT", []) or [])),
        ]
        text = " ".join(fields).lower()
        caution_patterns = (
            "whole_image_context",
            "whole image context",
            "multi_region_support",
            "crosscheck_before",
            "before_definitive_normal",
            "before_effusion_exclusion",
            "before_pneumothorax_exclusion",
            "before_consolidation_exclusion",
            "before_mediastinal_conclusion",
            "require_same_side_region_support",
            "needs_multi_region_support",
            "must_check_",
            " before exclusion",
        )
        return "caution" if any(p in text for p in caution_patterns) else "content"

    @staticmethod
    def _candidate_score_dimensions(row: Dict[str, Any]) -> Dict[str, float]:
        if not isinstance(row, dict):
            return {
                "clinical_value_score": 0.0,
                "actionability_score": 0.0,
                "stability_prior_score": 0.0,
                "generalization_score": 0.0,
                "prompt_leverage_score": 0.0,
            }
        instr = row.get("instruction", {}) if isinstance(row.get("instruction", {}), dict) else {}
        fields: List[str] = [
            str(row.get("rule_id", "")),
            str(row.get("title", "")),
            str(row.get("subtype", "")),
            str(row.get("topic", "")),
            str(instr.get("summary", "")),
            str(instr.get("template_hint", "")),
            " ".join(str(x) for x in (instr.get("do", []) or [])),
            " ".join(str(x) for x in (instr.get("dont", []) or [])),
            " ".join(str(x) for x in (row.get("DO", []) or [])),
            " ".join(str(x) for x in (row.get("DONT", []) or [])),
            str(row.get("rationale", "")),
        ]
        text = " ".join(fields).lower()
        clinical_value_score = 0.0
        actionability_score = 0.0
        stability_prior_score = 0.0
        generalization_score = 0.0
        prompt_leverage_score = 0.0
        high_value_topics = {
            "underreporting_subtle_abnormality",
            "pneumothorax_reporting",
            "preserve_supported_device_and_tube_findings",
            "preserve_supported_interval_change_language",
            "report_supported_pleural_findings_conservatively",
            "report_supported_focal_lung_opacity_conservatively",
            "report_supported_parenchymal_and_congestive_findings",
            "avoid_undercalling_cardiomediastinal_findings",
            "avoid_laterality_or_location_inconsistency",
            "avoid_definitive_normal_when_evidence_is_conflicting",
            "avoid_definitive_normal_when_supported_abnormality_exists",
            "preserve_supported_postoperative_or_chronic_findings",
            "preserve_supported_severity_modifiers",
        }
        if any(topic in text for topic in high_value_topics):
            clinical_value_score += 3.0
            actionability_score += 0.8
            stability_prior_score += 0.4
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
            "left",
            "right",
            "location consistency",
            "airspace opacity",
            "cardiac silhouette",
            "cardiomegaly",
            "cardiomediastinal",
            "ap portable",
            "subtle abnormal",
            "conflicting evidence",
            "interval-change",
        )
        for term in plus_terms:
            if term in text:
                clinical_value_score += 1.0
        for term in (
            "report",
            "mention",
            "preserve",
            "avoid",
            "include",
            "state",
            "do not",
            "impression",
            "findings",
            "explicitly",
            "conservative wording",
            "side-specific",
        ):
            if term in text:
                actionability_score += 0.6
        for term in (
            "conservative wording",
            "projection-aware",
            "when supported",
            "image-supported",
            "do not over-upgrade",
            "do not invent",
            "do not normalize",
        ):
            if term in text:
                stability_prior_score += 0.5
        for term in (
            "whole-image context",
            "whole image context",
            "multi-region support",
            "multi region support",
            "before exclusion",
            "avoid definitive exclusion",
            "broad exclusion",
            "cross-check before exclusion",
            "crosscheck before exclusion",
        ):
            if term in text:
                stability_prior_score -= 0.8
        if any(x in text for x in ("when ", "do not", "mention", "preserve", "include")):
            generalization_score += 0.6
        if any(x in text for x in ("impression", "findings", "template_hint", "wording")):
            prompt_leverage_score += 0.6
        return {
            "clinical_value_score": float(clinical_value_score),
            "actionability_score": float(actionability_score),
            "stability_prior_score": float(stability_prior_score),
            "generalization_score": float(generalization_score),
            "prompt_leverage_score": float(prompt_leverage_score),
        }

    @staticmethod
    def _candidate_value_score(row: Dict[str, Any]) -> float:
        if not isinstance(row, dict):
            return -1.0
        instr = row.get("instruction", {}) if isinstance(row.get("instruction", {}), dict) else {}
        fields: List[str] = [
            str(row.get("rule_id", "")),
            str(row.get("title", "")),
            str(row.get("subtype", "")),
            str(row.get("topic", "")),
            str(instr.get("summary", "")),
            str(instr.get("template_hint", "")),
            " ".join(str(x) for x in (instr.get("do", []) or [])),
            " ".join(str(x) for x in (instr.get("dont", []) or [])),
            " ".join(str(x) for x in (row.get("DO", []) or [])),
            " ".join(str(x) for x in (row.get("DONT", []) or [])),
            str(row.get("rationale", "")),
        ]
        text = " ".join(fields).lower()
        dims = CodexUpdater._candidate_score_dimensions(row)
        score = (
            0.45 * float(dims.get("clinical_value_score", 0.0))
            + 0.30 * float(dims.get("actionability_score", 0.0))
            + 0.25 * float(dims.get("stability_prior_score", 0.0))
            + 0.10 * float(dims.get("generalization_score", 0.0))
            + 0.10 * float(dims.get("prompt_leverage_score", 0.0))
        )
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
        if not any(x in text for x in action_words):
            score -= 0.8
        if not any(x in text for x in finding_words):
            score -= 0.8
        return float(score)

    @staticmethod
    def _select_content_shadow_backfill_ids(
        *,
        shadow_rows: List[Dict[str, Any]],
        exclude_ids: Set[str],
        max_keep: int = 2,
    ) -> List[str]:
        ranked: List[tuple[float, int, str]] = []
        for row in shadow_rows or []:
            if not isinstance(row, dict):
                continue
            rid = str(row.get("rule_id", "")).strip()
            if not rid or rid in exclude_ids:
                continue
            family = str(row.get("rule_family", "")).strip().lower()
            if family and family != "content":
                continue
            score = float(row.get("candidate_value_score", 0.0))
            support = int(row.get("support_count", 0))
            # Keep only non-trivial candidates for backfill.
            if score < 0.2:
                continue
            ranked.append((score, support, rid))
        ranked = sorted(ranked, key=lambda x: (x[0], x[1], x[2]), reverse=True)
        return [rid for _, _, rid in ranked[: max(0, int(max_keep))]]

    def _apply_caution_promotion_guard(self, *, accepted: bool, result: Dict[str, Any], family: str) -> tuple[bool, str]:
        fam = str(family or "").strip().lower()
        if fam != "caution":
            return bool(accepted), ""
        if not accepted:
            return False, ""
        warning_rows = list(result.get("warnings", []) or [])
        if warning_rows:
            return False, "caution_distribution_warning"
        metric_gain = result.get("metric_gain", {}) if isinstance(result.get("metric_gain", {}), dict) else {}
        chex = float(metric_gain.get("f1chexbert_all_micro_f1", 0.0))
        rad = float(metric_gain.get("radgraph_partial", 0.0))
        green = float(metric_gain.get("green", 0.0))
        min_chex = max(0.01, float(self.cfg.validation_min_gain_chexbert_all_micro_f1))
        min_rad = max(0.01, float(self.cfg.validation_min_gain_radgraph_simple))
        min_green = max(0.01, float(self.cfg.validation_min_gain_green))
        if not (chex >= min_chex and rad >= min_rad and green >= min_green):
            return False, "caution_gain_too_small"
        return True, ""

    @staticmethod
    def _is_prototype_candidate(row: Dict[str, Any]) -> bool:
        if not isinstance(row, dict):
            return False
        support = int(row.get("support_count", 0) or 0)
        maturity = float(
            row.get(
                "candidate_maturity_score",
                row.get("prototype_maturity_score", 0.0),
            )
            or 0.0
        )
        quality = float(row.get("bundle_quality_score", 0.0) or 0.0)
        boundaries = list(row.get("common_failure_boundaries", []) or [])
        return bool((support >= 2 and maturity >= 0.60) or (support >= 2 and quality >= 0.55 and boundaries))

    def _prototype_soft_defer_decision(self, *, result: Dict[str, Any], candidate_row: Dict[str, Any]) -> bool:
        if not isinstance(result, dict):
            return False
        metric_gain = result.get("metric_gain", {}) if isinstance(result.get("metric_gain", {}), dict) else {}
        primary_gain = float(result.get("primary_gain", 0.0))
        green = float(metric_gain.get("green", 0.0))
        rad = float(metric_gain.get("radgraph_partial", 0.0))
        chex = float(metric_gain.get("f1chexbert_all_micro_f1", 0.0))
        targeted = result.get("targeted_validation", {}) if isinstance(result.get("targeted_validation", {}), dict) else {}
        targeted_support = str(targeted.get("targeted_decision_support", "")).strip().lower()
        maturity = float(
            (candidate_row or {}).get(
                "candidate_maturity_score",
                (candidate_row or {}).get("prototype_maturity_score", 0.0),
            )
            or 0.0
        )
        no_hard_fail = (
            green >= float(self.cfg.validation_stage2_prototype_hard_fail_green)
            and rad >= float(self.cfg.validation_stage2_prototype_hard_fail_radgraph)
        )
        weak_positive = (
            primary_gain > float(self.cfg.validation_stage2_prototype_defer_primary_gain_min)
            or targeted_support == "positive"
            or chex >= float(self.cfg.validation_stage2_prototype_core_chex_min_gain)
        )
        # Prototype-first keep policy: if maturity is reasonable and no catastrophic regressions,
        # keep it alive even when accept floor is not met.
        return bool(no_hard_fail and (weak_positive or maturity >= 0.60))

    @staticmethod
    def _collect_template_proposals(rule_state: Dict[str, Any]) -> List[Dict[str, Any]]:
        rows = (rule_state or {}).get("rules", {}) if isinstance((rule_state or {}).get("rules", {}), dict) else {}
        out: List[Dict[str, Any]] = []
        for rid, row in rows.items():
            if not isinstance(row, dict):
                continue
            if not bool(row.get("template_proposal_ready", False)):
                continue
            boundaries = list(row.get("common_failure_boundaries", []) or [])
            topic = str(row.get("topic", "") or "")
            out.append(
                {
                    "topic": topic,
                    "rule_id": str(rid),
                    "support_count": int(row.get("recent_support", 0) or 0),
                    "rounds_observed": int(row.get("rounds_observed", 0) or 0),
                    "prototype_maturity_mean": float(row.get("prototype_maturity_mean", 0.0) or 0.0),
                    "common_failure_boundaries": boundaries,
                    "suggested_template_title": f"Template: {topic.replace('_', ' ').title()}",
                    "suggested_trigger": "Use this template when the image supports the target finding pattern, or when Findings already preserves a clinically relevant abnormality that must remain internally consistent in Impression.",
                    "suggested_do": [
                        "Preserve supported abnormality or comparison information.",
                        "Keep side, location, and severity detail when supported.",
                        "Use conservative wording when certainty is limited.",
                        "Maintain consistency between Findings and Impression.",
                    ],
                    "suggested_dont": [
                        "Do not erase supported abnormality with broad normal-template wording.",
                        "Do not negate supported findings in Impression.",
                        "Do not upgrade equivocal evidence into a stronger unsupported conclusion.",
                        "Do not drop side, location, or severity detail that is already supported.",
                    ],
                    "proposal_reason": str(row.get("template_proposal_reason", "") or "repeated_prototype_topic_with_stable_boundary"),
                }
            )
        return sorted(out, key=lambda x: (float(x.get("prototype_maturity_mean", 0.0)), int(x.get("rounds_observed", 0))), reverse=True)

    def generate_updated_codex(
        self,
        *,
        current_codex: List[Dict[str, Any]],
        rule_bank: List[Dict[str, Any]],
        curator_output: Dict[str, Any],
        rule_state: Dict[str, Any] | None = None,
        allow_shadow_promotion: bool = False,
        validation_samples: List[CaseSample] | None = None,
        generator: Any | None = None,
        evaluator: Any | None = None,
        max_active_rules: int | None = None,
        max_new_active_rules_per_round: int | None = None,
    ) -> Dict[str, Any]:
        promote = self.decide_to_promote(
            curator_output=curator_output,
            current_codex=current_codex,
            rule_bank=rule_bank,
        )
        strengthen = self.decide_to_strengthen(
            curator_output=curator_output,
            current_codex=current_codex,
        )

        rule_bank_by_id = {str(r.get("rule_id", "")): r for r in rule_bank}
        updated = [dict(row) for row in current_codex]
        updated_by_id = {str(r.get("rule_id", "")): r for r in updated}
        existing_rule_revision_candidates = [
            x
            for x in (curator_output.get("existing_rule_revision_candidates", []) or [])
            if (
                isinstance(x, dict)
                and str(x.get("rule_id", "")).strip()
                and str(x.get("matched_rule_source", "codex")).strip().lower() in {"codex", "mixed", ""}
            )
        ]
        applied_existing_rule_revisions: List[Dict[str, Any]] = []
        for row in existing_rule_revision_candidates:
            rid = str(row.get("rule_id", "")).strip()
            if rid not in updated_by_id:
                continue
            support = int(row.get("support_count", 0) or 0)
            if support < int(self.cfg.existing_rule_revision_min_support):
                continue
            cur = updated_by_id.get(rid, {})
            if not isinstance(cur, dict):
                continue
            old_priority = float(cur.get("priority", 0.5) or 0.5)
            suggested_actions = [str(x).strip().lower() for x in (row.get("suggested_actions", []) or []) if str(x).strip()]
            failure_modes = [str(x).strip().lower() for x in (row.get("failure_modes", []) or []) if str(x).strip()]
            noncompliance_next = int(cur.get("noncompliance_count", 0) or 0) + int(max(1, support))
            cur["noncompliance_count"] = int(noncompliance_next)
            cur["needs_strengthening"] = True
            if ("clarify_existing_rule" in suggested_actions) or any(x in {"rule_too_vague"} for x in failure_modes):
                cur["needs_clarification"] = True
            priority_boost = 0.0
            if ("raise_rule_priority" in suggested_actions) or ("not_selected" in failure_modes):
                priority_boost = float(self.cfg.existing_rule_priority_boost_step)
            if priority_boost > 0.0:
                new_priority = min(float(self.cfg.existing_rule_priority_max), old_priority + priority_boost)
                if new_priority > old_priority:
                    cur["priority"] = float(new_priority)
                    cur["priority_boost_count"] = int(cur.get("priority_boost_count", 0) or 0) + 1
            cur["existing_rule_revision_last_round"] = {
                "support_count": int(support),
                "suggested_actions": suggested_actions[:4],
                "failure_modes": failure_modes[:4],
                "topics": [str(x).strip() for x in (row.get("topics", []) or []) if str(x).strip()][:6],
            }
            updated_by_id[rid] = cur
            applied_existing_rule_revisions.append(
                {
                    "rule_id": rid,
                    "support_count": int(support),
                    "old_priority": float(old_priority),
                    "new_priority": float(cur.get("priority", old_priority) or old_priority),
                    "noncompliance_count": int(cur.get("noncompliance_count", 0) or 0),
                    "needs_strengthening": bool(cur.get("needs_strengthening", False)),
                    "needs_clarification": bool(cur.get("needs_clarification", False)),
                    "priority_boost_count": int(cur.get("priority_boost_count", 0) or 0),
                    "suggested_actions": suggested_actions[:4],
                    "failure_modes": failure_modes[:4],
                }
            )

        candidate_existing_rule_ids = list(promote["promote_existing_rule_ids"])
        candidate_shadow_rule_ids = list(promote["promote_shadow_rule_ids"]) if allow_shadow_promotion else []
        candidate_evidence_usage_rule_ids = (
            list(promote.get("promote_evidence_usage_rule_ids", [])) if allow_shadow_promotion else []
        )
        candidate_prototype_rule_ids = (
            [
                str(x.get("rule_id", "")).strip()
                for x in (curator_output.get("prototype_rule_drafts", []) or [])
                if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
            ]
            if allow_shadow_promotion
            else []
        )
        accepted_existing_rule_ids: List[str] = []
        accepted_shadow_rule_ids: List[str] = []
        accepted_evidence_usage_rule_ids: List[str] = []
        accepted_prototype_rule_ids: List[str] = []
        deferred_shadow_rule_ids: List[str] = []
        deferred_prototype_rule_ids: List[str] = []
        rejected_candidate_rule_ids: List[str] = []
        validation_details: List[Dict[str, Any]] = []
        candidate_entry_detail: Dict[str, Dict[str, Any]] = {}
        gate_summary_counter: Counter[str] = Counter()
        total_candidates = (
            len(candidate_existing_rule_ids)
            + len(candidate_shadow_rule_ids)
            + len(candidate_evidence_usage_rule_ids)
            + len(candidate_prototype_rule_ids)
        )
        validated_done = 0
        state_rules_by_id = (
            (rule_state or {}).get("rules", {})
            if isinstance((rule_state or {}).get("rules", {}), dict)
            else {}
        )
        state_by_topic: Dict[str, Dict[str, Any]] = {}
        state_by_topic_norm: Dict[str, Dict[str, Any]] = {}
        for rid0, row0 in state_rules_by_id.items():
            if not isinstance(row0, dict):
                continue
            t0 = str(row0.get("topic", "")).strip().lower()
            if not t0:
                continue
            prev = state_by_topic.get(t0)
            if prev is None:
                state_by_topic[t0] = row0
                nt0 = _norm_topic(t0)
                if nt0 and (nt0 not in state_by_topic_norm):
                    state_by_topic_norm[nt0] = row0
                continue
            prev_support = self._safe_int(prev.get("cumulative_support", 0))
            cur_support = self._safe_int(row0.get("cumulative_support", 0))
            if cur_support >= prev_support:
                state_by_topic[t0] = row0
                nt0 = _norm_topic(t0)
                if nt0:
                    prev_norm = state_by_topic_norm.get(nt0)
                    prev_norm_support = self._safe_int((prev_norm or {}).get("cumulative_support", 0))
                    if (prev_norm is None) or (cur_support >= prev_norm_support):
                        state_by_topic_norm[nt0] = row0

        def _resolve_state_row(rule_id: str, topic: str = "") -> Dict[str, Any]:
            by_id = state_rules_by_id.get(str(rule_id).strip(), {})
            if isinstance(by_id, dict) and by_id:
                return by_id
            topic_l = str(topic or "").strip().lower()
            if topic_l:
                by_topic = state_by_topic.get(topic_l, {})
                if isinstance(by_topic, dict) and by_topic:
                    return by_topic
                by_topic_norm = state_by_topic_norm.get(_norm_topic(topic_l), {})
                if isinstance(by_topic_norm, dict) and by_topic_norm:
                    return by_topic_norm
            return {}

        support_map = {
            str(x.get("rule_id", "")): int(max(x.get("match_count", 0), x.get("violation_count", 0)))
            for x in (curator_output.get("mapped_to_existing", []) or [])
            if isinstance(x, dict)
        }
        shadow_support_map = {
            str(x.get("rule_id", "")).strip(): int(x.get("support_count", 0))
            for x in (curator_output.get("shadow_rule_drafts", []) or [])
            if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
        }
        shadow_by_id_all = {
            str(x.get("rule_id", "")).strip(): x
            for x in (curator_output.get("shadow_rule_drafts", []) or [])
            if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
        }
        evidence_usage_support_map = {
            str(x.get("rule_id", "")).strip(): int(x.get("support_count", 0))
            for x in (curator_output.get("evidence_usage_rule_drafts", []) or [])
            if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
        }
        evidence_usage_by_id_all = {
            str(x.get("rule_id", "")).strip(): x
            for x in (curator_output.get("evidence_usage_rule_drafts", []) or [])
            if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
        }
        prototype_support_map = {
            str(x.get("rule_id", "")).strip(): int(x.get("support_count", 0))
            for x in (curator_output.get("prototype_rule_drafts", []) or [])
            if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
        }
        prototype_by_id_all = {
            str(x.get("rule_id", "")).strip(): x
            for x in (curator_output.get("prototype_rule_drafts", []) or [])
            if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
        }
        if allow_shadow_promotion:
            min_support = int(self.cfg.promote_shadow_min_support)
            multi_round_low_support_gate = max(1, min_support - 2)
            promote_shadow_set = set(promote.get("promote_shadow_rule_ids", []))
            promote_evidence_set = set(promote.get("promote_evidence_usage_rule_ids", []))
            for rid, row in shadow_by_id_all.items():
                support = int(row.get("support_count", 0))
                topic = str(row.get("topic", "")).strip().lower()
                text_blob = " ".join(
                    [
                        str(row.get("topic", "")),
                        str(row.get("title", "")),
                        str(row.get("rationale", "")),
                        " ".join(str(x) for x in (row.get("DO", []) or [])),
                        " ".join(str(x) for x in (row.get("DONT", []) or [])),
                    ]
                )
                dims = row.get("candidate_score_dimensions", {})
                if not isinstance(dims, dict):
                    dims = self._candidate_score_dimensions(row)
                clinical = float(dims.get("clinical_value_score", 0.0))
                actionability = float(dims.get("actionability_score", 0.0))
                state_row = _resolve_state_row(rid, topic)
                current_state = str(state_row.get("current_state", "")).strip().lower()
                soft_defer_count = int(state_row.get("soft_defer_count", 0))
                defer_count = int(state_row.get("defer_count", 0))
                rounds_observed = int(state_row.get("rounds_observed", 0))
                promotion_candidate_count = int(state_row.get("promotion_candidate_count", 0))
                cumulative_support = int(state_row.get("cumulative_support", 0))
                recent_support = int(state_row.get("recent_support", 0))
                gain_mean = float(state_row.get("cumulative_primary_gain_mean", 0.0))
                hard_fail_count = int(state_row.get("hard_fail_count", 0))
                template_revision_needed = bool(state_row.get("template_revision_needed", False))
                high_value = self._is_high_value_topic(topic, text_blob)

                reasons: List[str] = []
                entered_single_gate = support >= min_support
                entered_bootstrap_gate = False
                entered_multi_gate = False
                if entered_single_gate:
                    reasons.append("entered_via_single_round_support_gate")
                has_real_multi_round_history = bool(
                    rounds_observed >= 2
                    or promotion_candidate_count >= 2
                    or current_state in {"shadow_high_value_hold", "shadow_promotion_ready"}
                    or cumulative_support > recent_support
                )
                if has_real_multi_round_history:
                    if current_state == "shadow_promotion_ready":
                        entered_multi_gate = True
                        reasons.append("entered_via_promotion_ready_override")
                    if current_state == "shadow_high_value_hold":
                        entered_multi_gate = True
                        reasons.append("kept_due_to_high_value_hold_state")
                    if soft_defer_count >= 1:
                        entered_multi_gate = True
                    if defer_count >= 1 and clinical >= 2.0:
                        entered_multi_gate = True
                    if template_revision_needed and high_value:
                        entered_multi_gate = True
                        reasons.append("needs_template_revision")
                    if cumulative_support >= multi_round_low_support_gate and cumulative_support > recent_support:
                        entered_multi_gate = True
                    if gain_mean >= -0.001 and promotion_candidate_count >= 2:
                        entered_multi_gate = True
                if (
                    (not entered_single_gate)
                    and (not entered_multi_gate)
                    and rounds_observed <= 1
                    and high_value
                    and clinical >= 2.0
                    and actionability >= 0.6
                    and hard_fail_count <= 0
                    and current_state != "shadow_retired"
                ):
                    entered_bootstrap_gate = True
                if current_state == "shadow_retired":
                    entered_multi_gate = False
                    entered_bootstrap_gate = False
                    reasons.append("deprioritized_due_to_hard_fail_history")

                if entered_single_gate or entered_bootstrap_gate or entered_multi_gate:
                    promote_shadow_set.add(rid)
                    if entered_single_gate:
                        gate_summary_counter["entered_via_single_round_support_gate"] += 1
                    if entered_bootstrap_gate:
                        gate_summary_counter["entered_via_bootstrap_high_value_gate"] += 1
                        reasons.append("entered_via_bootstrap_high_value_gate")
                    if entered_multi_gate:
                        gate_summary_counter["entered_via_multi_round_state_gate"] += 1
                        reasons.append("entered_via_multi_round_state_gate")
                else:
                    reasons.append("excluded_by_candidate_gate")
                candidate_entry_detail[rid] = {
                    "source": "shadow",
                    "entered": bool(entered_single_gate or entered_bootstrap_gate or entered_multi_gate),
                    "entered_via_single_round_support_gate": bool(entered_single_gate),
                    "entered_via_bootstrap_high_value_gate": bool(entered_bootstrap_gate),
                    "entered_via_multi_round_state_gate": bool(entered_multi_gate),
                    "current_state": current_state,
                    "rounds_observed": int(rounds_observed),
                    "promotion_candidate_count": int(promotion_candidate_count),
                    "support_count": int(support),
                    "cumulative_support": int(cumulative_support),
                    "recent_support": int(recent_support),
                    "cumulative_primary_gain_mean": float(gain_mean),
                    "template_revision_needed": bool(template_revision_needed),
                    "template_revision_priority": float(state_row.get("template_revision_priority", 0.0) or 0.0),
                    "template_revision_reason": str(state_row.get("template_revision_reason", "") or ""),
                    "entry_reasons": sorted(set(reasons)),
                }
            for rid, row in evidence_usage_by_id_all.items():
                support = int(row.get("support_count", 0))
                topic = str(row.get("topic", "")).strip().lower()
                state_row = _resolve_state_row(rid, topic)
                current_state = str(state_row.get("current_state", "")).strip().lower()
                cumulative_support = int(state_row.get("cumulative_support", 0))
                soft_defer_count = int(state_row.get("soft_defer_count", 0))
                min_evidence_support = max(min_support, 6)
                reasons: List[str] = []
                entered_single_gate = support >= min_evidence_support
                entered_bootstrap_gate = False
                rounds_observed = int(state_row.get("rounds_observed", 0))
                promotion_candidate_count = int(state_row.get("promotion_candidate_count", 0))
                recent_support = int(state_row.get("recent_support", 0))
                has_real_multi_round_history = bool(
                    rounds_observed >= 2
                    or promotion_candidate_count >= 2
                    or current_state in {"shadow_high_value_hold", "shadow_promotion_ready"}
                    or cumulative_support > recent_support
                )
                entered_multi_gate = False
                if has_real_multi_round_history:
                    entered_multi_gate = current_state in {"shadow_high_value_hold", "shadow_promotion_ready"} or (
                        soft_defer_count >= 1
                    ) or (cumulative_support >= max(2, min_evidence_support - 2) and cumulative_support > recent_support)
                if entered_single_gate:
                    reasons.append("entered_via_single_round_support_gate")
                if current_state == "shadow_promotion_ready":
                    reasons.append("entered_via_promotion_ready_override")
                if entered_single_gate or entered_bootstrap_gate or entered_multi_gate:
                    promote_evidence_set.add(rid)
                    if entered_single_gate:
                        gate_summary_counter["entered_via_single_round_support_gate"] += 1
                    if entered_bootstrap_gate:
                        gate_summary_counter["entered_via_bootstrap_high_value_gate"] += 1
                    if entered_multi_gate:
                        gate_summary_counter["entered_via_multi_round_state_gate"] += 1
                        reasons.append("entered_via_multi_round_state_gate")
                else:
                    reasons.append("excluded_by_candidate_gate")
                candidate_entry_detail[rid] = {
                    "source": "evidence_usage",
                    "entered": bool(entered_single_gate or entered_bootstrap_gate or entered_multi_gate),
                    "entered_via_single_round_support_gate": bool(entered_single_gate),
                    "entered_via_bootstrap_high_value_gate": bool(entered_bootstrap_gate),
                    "entered_via_multi_round_state_gate": bool(entered_multi_gate),
                    "current_state": current_state,
                    "rounds_observed": int(rounds_observed),
                    "promotion_candidate_count": int(promotion_candidate_count),
                    "support_count": int(support),
                    "cumulative_support": int(cumulative_support),
                    "recent_support": int(recent_support),
                    "template_revision_needed": bool(state_row.get("template_revision_needed", False)),
                    "template_revision_priority": float(state_row.get("template_revision_priority", 0.0) or 0.0),
                    "template_revision_reason": str(state_row.get("template_revision_reason", "") or ""),
                    "entry_reasons": sorted(set(reasons)),
                }
            prototype_set: Set[str] = set()
            for rid, row in prototype_by_id_all.items():
                support = int(row.get("support_count", 0))
                topic = str(row.get("topic", "")).strip().lower()
                state_row = _resolve_state_row(rid, topic)
                rounds_observed = int(state_row.get("rounds_observed", 0))
                current_state = str(state_row.get("current_state", "")).strip().lower()
                maturity = float(row.get("candidate_maturity_score", row.get("prototype_maturity_score", 0.0)) or 0.0)
                reasons: List[str] = []
                entered_single_gate = bool(support >= 2 and maturity >= 0.60)
                entered_bootstrap_gate = bool(self._is_prototype_candidate(row))
                entered_multi_gate = bool(
                    rounds_observed >= int(self.cfg.prototype_keep_shadow_min_rounds)
                    or current_state in {"shadow_high_value_hold", "shadow_promotion_ready"}
                )
                if entered_single_gate:
                    reasons.append("entered_via_single_round_support_gate")
                if entered_bootstrap_gate:
                    reasons.append("entered_via_bootstrap_high_value_gate")
                if entered_multi_gate:
                    reasons.append("entered_via_multi_round_state_gate")
                entered = bool(entered_single_gate or entered_bootstrap_gate or entered_multi_gate)
                if entered:
                    prototype_set.add(rid)
                    if entered_single_gate:
                        gate_summary_counter["entered_via_single_round_support_gate"] += 1
                    if entered_bootstrap_gate:
                        gate_summary_counter["entered_via_bootstrap_high_value_gate"] += 1
                    if entered_multi_gate:
                        gate_summary_counter["entered_via_multi_round_state_gate"] += 1
                else:
                    reasons.append("excluded_by_candidate_gate")
                candidate_entry_detail[rid] = {
                    "source": "prototype",
                    "entered": entered,
                    "entered_via_single_round_support_gate": bool(entered_single_gate),
                    "entered_via_bootstrap_high_value_gate": bool(entered_bootstrap_gate),
                    "entered_via_multi_round_state_gate": bool(entered_multi_gate),
                    "current_state": str(state_row.get("current_state", "")).strip().lower(),
                    "rounds_observed": int(rounds_observed),
                    "promotion_candidate_count": int(state_row.get("promotion_candidate_count", 0)),
                    "support_count": int(support),
                    "cumulative_support": int(state_row.get("cumulative_support", 0)),
                    "recent_support": int(state_row.get("recent_support", 0)),
                    "cumulative_primary_gain_mean": float(state_row.get("cumulative_primary_gain_mean", 0.0)),
                    "template_revision_needed": bool(state_row.get("template_revision_needed", False)),
                    "template_revision_priority": float(state_row.get("template_revision_priority", 0.0) or 0.0),
                    "template_revision_reason": str(state_row.get("template_revision_reason", "") or ""),
                    "candidate_maturity_score": float(maturity),
                    "prototype_maturity_score": float(row.get("prototype_maturity_score", 0.0) or 0.0),
                    "entry_reasons": sorted(set(reasons)),
                }
            candidate_prototype_rule_ids = sorted(prototype_set)
            promote["promote_shadow_rule_ids"] = sorted(set(promote_shadow_set))
            promote["promote_evidence_usage_rule_ids"] = sorted(set(promote_evidence_set))
            candidate_shadow_rule_ids = list(promote["promote_shadow_rule_ids"])
            candidate_evidence_usage_rule_ids = list(promote["promote_evidence_usage_rule_ids"])
        content_shadow_backfill_ids: List[str] = []
        if allow_shadow_promotion:
            # Keep discovery alive: if promoted shadow is empty, backfill up to 2 high-value content shadows.
            current_shadow = [shadow_by_id_all.get(rid, {}) for rid in candidate_shadow_rule_ids]
            content_shadow_count = sum(
                1 for row in current_shadow if str((row or {}).get("rule_family", "")).strip().lower() == "content"
            )
            if content_shadow_count == 0:
                content_shadow_backfill_ids = self._select_content_shadow_backfill_ids(
                    shadow_rows=list(shadow_by_id_all.values()),
                    exclude_ids=set(updated_by_id.keys()) | set(candidate_shadow_rule_ids),
                    max_keep=2,
                )
                candidate_shadow_rule_ids.extend(content_shadow_backfill_ids)
        candidate_meta: Dict[tuple[str, str], Dict[str, Any]] = {}
        for rid in candidate_existing_rule_ids:
            row = dict(rule_bank_by_id.get(rid, {}))
            family = str(row.get("rule_family", "")).strip().lower() or self._infer_rule_family(row)
            score = float(row.get("candidate_value_score", self._candidate_value_score(row)))
            dims = row.get("candidate_score_dimensions", {})
            if not isinstance(dims, dict):
                dims = self._candidate_score_dimensions(row)
            state_row = _resolve_state_row(rid, str(row.get("topic", "")).strip().lower())
            candidate_meta[("existing", rid)] = {
                "rule_family": "caution" if family == "caution" else "content",
                "candidate_value_score": score,
                "candidate_score_dimensions": dict(dims),
                "support_count": int(support_map.get(rid, 0)),
                "state_row": dict(state_row),
                "multi_round_rank_score": self._multi_round_candidate_score(
                    candidate_value_score=score,
                    support_count=int(support_map.get(rid, 0)),
                    candidate_dims=dict(dims),
                    state_row=dict(state_row),
                ),
            }
        for rid in candidate_shadow_rule_ids:
            row = dict(shadow_by_id_all.get(rid, {}))
            family = str(row.get("rule_family", "")).strip().lower() or self._infer_rule_family(row)
            score = float(row.get("candidate_value_score", self._candidate_value_score(row)))
            dims = row.get("candidate_score_dimensions", {})
            if not isinstance(dims, dict):
                dims = self._candidate_score_dimensions(row)
            topic = str(row.get("topic", "")).strip().lower()
            state_row = _resolve_state_row(rid, topic)
            candidate_meta[("shadow", rid)] = {
                "rule_family": "caution" if family == "caution" else "content",
                "candidate_value_score": score,
                "candidate_score_dimensions": dict(dims),
                "support_count": int(shadow_support_map.get(rid, 0)),
                "candidate_source": "shadow_rule_drafts",
                "state_row": dict(state_row),
                "multi_round_rank_score": self._multi_round_candidate_score(
                    candidate_value_score=score,
                    support_count=int(shadow_support_map.get(rid, 0)),
                    candidate_dims=dict(dims),
                    state_row=dict(state_row),
                ),
            }
        for rid in candidate_evidence_usage_rule_ids:
            row = dict(evidence_usage_by_id_all.get(rid, {}))
            family = str(row.get("rule_family", "")).strip().lower() or self._infer_rule_family(row)
            score = float(row.get("candidate_value_score", self._candidate_value_score(row)))
            dims = row.get("candidate_score_dimensions", {})
            if not isinstance(dims, dict):
                dims = self._candidate_score_dimensions(row)
            topic = str(row.get("topic", "")).strip().lower()
            state_row = _resolve_state_row(rid, topic)
            candidate_meta[("evidence_usage", rid)] = {
                "rule_family": "caution" if family == "caution" else "content",
                "candidate_value_score": score,
                "candidate_score_dimensions": dict(dims),
                "support_count": int(evidence_usage_support_map.get(rid, 0)),
                "candidate_source": "evidence_usage_rule_drafts",
                "state_row": dict(state_row),
                "multi_round_rank_score": self._multi_round_candidate_score(
                    candidate_value_score=score,
                    support_count=int(evidence_usage_support_map.get(rid, 0)),
                    candidate_dims=dict(dims),
                    state_row=dict(state_row),
                ),
            }
        for rid in candidate_prototype_rule_ids:
            row = dict(prototype_by_id_all.get(rid, {}))
            score = float(row.get("candidate_value_score", self._candidate_value_score(row)))
            dims = row.get("candidate_score_dimensions", {})
            if not isinstance(dims, dict):
                dims = self._candidate_score_dimensions(row)
            topic = str(row.get("topic", "")).strip().lower()
            state_row = _resolve_state_row(rid, topic)
            candidate_meta[("prototype", rid)] = {
                "rule_family": "content",
                "candidate_value_score": score,
                "candidate_score_dimensions": dict(dims),
                "support_count": int(prototype_support_map.get(rid, 0)),
                "candidate_source": "prototype_rule_drafts",
                "state_row": dict(state_row),
                "candidate_maturity_score": float(row.get("candidate_maturity_score", row.get("prototype_maturity_score", 0.0)) or 0.0),
                "prototype_maturity_score": float(row.get("prototype_maturity_score", 0.0) or 0.0),
                "multi_round_rank_score": self._multi_round_candidate_score(
                    candidate_value_score=score + 0.6 * float(row.get("candidate_maturity_score", row.get("prototype_maturity_score", 0.0)) or 0.0),
                    support_count=int(prototype_support_map.get(rid, 0)),
                    candidate_dims=dict(dims),
                    state_row=dict(state_row),
                ),
            }
        for rid in candidate_existing_rule_ids:
            if rid in candidate_entry_detail:
                continue
            state_row = _resolve_state_row(rid, "")
            candidate_entry_detail[rid] = {
                "source": "existing",
                "entered": True,
                "entered_via_single_round_support_gate": True,
                "entered_via_bootstrap_high_value_gate": False,
                "entered_via_multi_round_state_gate": False,
                "current_state": str((state_row or {}).get("current_state", "") or ""),
                "rounds_observed": int((state_row or {}).get("rounds_observed", 0) or 0),
                "promotion_candidate_count": int((state_row or {}).get("promotion_candidate_count", 0) or 0),
                "support_count": int(support_map.get(rid, 0)),
                "cumulative_support": int((state_row or {}).get("cumulative_support", 0) or 0),
                "recent_support": int((state_row or {}).get("recent_support", 0) or 0),
                "cumulative_primary_gain_mean": float((state_row or {}).get("cumulative_primary_gain_mean", 0.0) or 0.0),
                "template_revision_needed": bool((state_row or {}).get("template_revision_needed", False)),
                "template_revision_priority": float((state_row or {}).get("template_revision_priority", 0.0) or 0.0),
                "template_revision_reason": str((state_row or {}).get("template_revision_reason", "") or ""),
                "entry_reasons": ["entered_via_single_round_support_gate"],
            }

        # Candidate value score is retained as a ranking/logging prior, but it is not
        # used as a hard pre-validation exclusion gate. This allows high-support or
        # repeatedly observed rules with negative heuristic priors to still be tested
        # by the validator.

        # Keep caution family sparse: at most one caution candidate per round.
        caution_rows: List[tuple[str, str, float, int]] = []
        for rid in candidate_existing_rule_ids:
            meta = candidate_meta.get(("existing", rid), {})
            if str(meta.get("rule_family", "content")) == "caution":
                caution_rows.append(
                    ("existing", rid, float(meta.get("candidate_value_score", 0.0)), int(meta.get("support_count", 0)))
                )
        for rid in candidate_shadow_rule_ids:
            meta = candidate_meta.get(("shadow", rid), {})
            if str(meta.get("rule_family", "content")) == "caution":
                caution_rows.append(
                    ("shadow", rid, float(meta.get("candidate_value_score", 0.0)), int(meta.get("support_count", 0)))
                )
        for rid in candidate_evidence_usage_rule_ids:
            meta = candidate_meta.get(("evidence_usage", rid), {})
            if str(meta.get("rule_family", "content")) == "caution":
                caution_rows.append(
                    (
                        "evidence_usage",
                        rid,
                        float(meta.get("candidate_value_score", 0.0)),
                        int(meta.get("support_count", 0)),
                    )
                )
        if len(caution_rows) > 1:
            caution_rows = sorted(caution_rows, key=lambda x: (x[2], x[3], x[1]), reverse=True)
            keep_src, keep_rid, _, _ = caution_rows[0]
            existing_caution_ids = {rid for src, rid, _, _ in caution_rows if src == "existing"}
            shadow_caution_ids = {rid for src, rid, _, _ in caution_rows if src == "shadow"}
            evidence_caution_ids = {rid for src, rid, _, _ in caution_rows if src == "evidence_usage"}
            candidate_existing_rule_ids = [
                rid
                for rid in candidate_existing_rule_ids
                if rid not in existing_caution_ids or (rid == keep_rid and keep_src == "existing")
            ]
            candidate_shadow_rule_ids = [
                rid
                for rid in candidate_shadow_rule_ids
                if rid not in shadow_caution_ids or (rid == keep_rid and keep_src == "shadow")
            ]
            candidate_evidence_usage_rule_ids = [
                rid
                for rid in candidate_evidence_usage_rule_ids
                if rid not in evidence_caution_ids or (rid == keep_rid and keep_src == "evidence_usage")
            ]

        max_candidates = int(self.cfg.max_validation_candidates)
        if max_candidates > 0:
            merged = [
                (
                    "existing",
                    rid,
                    float(candidate_meta.get(("existing", rid), {}).get("multi_round_rank_score", 0.0)),
                    float(candidate_meta.get(("existing", rid), {}).get("candidate_value_score", 0.0)),
                    int(candidate_meta.get(("existing", rid), {}).get("support_count", 0)),
                )
                for rid in candidate_existing_rule_ids
            ] + [
                (
                    "shadow",
                    rid,
                    float(candidate_meta.get(("shadow", rid), {}).get("multi_round_rank_score", 0.0)),
                    float(candidate_meta.get(("shadow", rid), {}).get("candidate_value_score", 0.0)),
                    int(candidate_meta.get(("shadow", rid), {}).get("support_count", 0)),
                )
                for rid in candidate_shadow_rule_ids
            ] + [
                (
                    "evidence_usage",
                    rid,
                    float(candidate_meta.get(("evidence_usage", rid), {}).get("multi_round_rank_score", 0.0)),
                    float(candidate_meta.get(("evidence_usage", rid), {}).get("candidate_value_score", 0.0)),
                    int(candidate_meta.get(("evidence_usage", rid), {}).get("support_count", 0)),
                )
                for rid in candidate_evidence_usage_rule_ids
            ] + [
                (
                    "prototype",
                    rid,
                    float(candidate_meta.get(("prototype", rid), {}).get("multi_round_rank_score", 0.0)),
                    float(candidate_meta.get(("prototype", rid), {}).get("candidate_value_score", 0.0)),
                    int(candidate_meta.get(("prototype", rid), {}).get("support_count", 0)),
                )
                for rid in candidate_prototype_rule_ids
            ]
            merged = sorted(merged, key=lambda x: (x[2], x[3], x[4], x[1]), reverse=True)[:max_candidates]
            keep_existing = {rid for src, rid, _, _, _ in merged if src == "existing"}
            keep_shadow = {rid for src, rid, _, _, _ in merged if src == "shadow"}
            keep_evidence_usage = {rid for src, rid, _, _, _ in merged if src == "evidence_usage"}
            keep_prototype = {rid for src, rid, _, _, _ in merged if src == "prototype"}
            candidate_existing_rule_ids = [rid for rid in candidate_existing_rule_ids if rid in keep_existing]
            candidate_shadow_rule_ids = [rid for rid in candidate_shadow_rule_ids if rid in keep_shadow]
            candidate_evidence_usage_rule_ids = [
                rid for rid in candidate_evidence_usage_rule_ids if rid in keep_evidence_usage
            ]
            candidate_prototype_rule_ids = [rid for rid in candidate_prototype_rule_ids if rid in keep_prototype]
        # Validate high-value candidates first.
        candidate_existing_rule_ids = sorted(
            candidate_existing_rule_ids,
            key=lambda rid: (
                float(candidate_meta.get(("existing", rid), {}).get("multi_round_rank_score", 0.0)),
                float(candidate_meta.get(("existing", rid), {}).get("candidate_value_score", 0.0)),
                int(candidate_meta.get(("existing", rid), {}).get("support_count", 0)),
                rid,
            ),
            reverse=True,
        )
        candidate_shadow_rule_ids = sorted(
            candidate_shadow_rule_ids,
            key=lambda rid: (
                float(candidate_meta.get(("shadow", rid), {}).get("multi_round_rank_score", 0.0)),
                float(candidate_meta.get(("shadow", rid), {}).get("candidate_value_score", 0.0)),
                int(candidate_meta.get(("shadow", rid), {}).get("support_count", 0)),
                rid,
            ),
            reverse=True,
        )
        candidate_evidence_usage_rule_ids = sorted(
            candidate_evidence_usage_rule_ids,
            key=lambda rid: (
                float(candidate_meta.get(("evidence_usage", rid), {}).get("multi_round_rank_score", 0.0)),
                float(candidate_meta.get(("evidence_usage", rid), {}).get("candidate_value_score", 0.0)),
                int(candidate_meta.get(("evidence_usage", rid), {}).get("support_count", 0)),
                rid,
            ),
            reverse=True,
        )
        candidate_prototype_rule_ids = sorted(
            candidate_prototype_rule_ids,
            key=lambda rid: (
                float(candidate_meta.get(("prototype", rid), {}).get("multi_round_rank_score", 0.0)),
                float(candidate_meta.get(("prototype", rid), {}).get("candidate_value_score", 0.0)),
                int(candidate_meta.get(("prototype", rid), {}).get("support_count", 0)),
                rid,
            ),
            reverse=True,
        )
        total_candidates = (
            len(candidate_existing_rule_ids)
            + len(candidate_shadow_rule_ids)
            + len(candidate_evidence_usage_rule_ids)
            + len(candidate_prototype_rule_ids)
        )

        can_validate = bool(generator is not None and validation_samples)
        subset_stage2 = (validation_samples or [])[: self.cfg.validation_subset_size]
        stage1_size = max(0, int(self.cfg.validation_stage1_size))
        if stage1_size <= 0:
            subset_stage1 = list(subset_stage2)
        else:
            subset_stage1 = list(subset_stage2[:stage1_size])
        baseline_metrics_stage1: Dict[str, float] | None = None
        baseline_metrics_stage2: Dict[str, float] | None = None
        has_stage2 = (len(subset_stage2) > len(subset_stage1)) and (not bool(self.cfg.validation_single_stage))
        if can_validate and subset_stage1:
            print(
                f"[MACE-CODEX-UPDATER][VALIDATE] start candidates={total_candidates} "
                f"stage1={len(subset_stage1)} stage2={len(subset_stage2)} "
                f"max_active={int(max_active_rules if max_active_rules is not None else self.cfg.max_active_rules)}"
            )
            baseline_metrics_stage1 = self._evaluate_with_rules(
                rules=[Rule.from_dict(self._coerce_rule_schema(r)) for r in current_codex if isinstance(r, dict)],
                samples=subset_stage1,
                generator=generator,
            )
            print(f"[MACE-CODEX-UPDATER][VALIDATE] baseline_stage1={baseline_metrics_stage1}")
            if has_stage2:
                baseline_metrics_stage2 = self._evaluate_with_rules(
                    rules=[Rule.from_dict(self._coerce_rule_schema(r)) for r in current_codex if isinstance(r, dict)],
                    samples=subset_stage2,
                    generator=generator,
                )
                print(f"[MACE-CODEX-UPDATER][VALIDATE] baseline_stage2={baseline_metrics_stage2}")

        def _detail_soft_defer(detail: Dict[str, Any]) -> bool:
            if not isinstance(detail, dict):
                return False
            for stage_key in ("stage2", "stage1"):
                stage_obj = detail.get(stage_key, {})
                if isinstance(stage_obj, dict):
                    acc = stage_obj.get("acceptance_check", {})
                    if isinstance(acc, dict) and bool(acc.get("soft_defer_shadow", False)):
                        return True
            acc = detail.get("acceptance_check", {})
            if isinstance(acc, dict) and bool(acc.get("soft_defer_shadow", False)):
                return True
            return False

        def _is_worth_cultivating(detail: Dict[str, Any], entry_info: Dict[str, Any]) -> bool:
            if not isinstance(detail, dict):
                return False
            reason = str(detail.get("decision_reason", "")).strip().lower()
            if reason in {"rejected_hard_fail_green", "rejected_hard_fail_radgraph"}:
                return False
            metric_gain = detail.get("metric_gain", {}) if isinstance(detail.get("metric_gain", {}), dict) else {}
            primary_gain = float(detail.get("primary_gain", 0.0) or 0.0)
            green = float(metric_gain.get("green", 0.0) or 0.0)
            rad = float(metric_gain.get("radgraph_partial", 0.0) or 0.0)
            targeted = detail.get("targeted_validation", {}) if isinstance(detail.get("targeted_validation", {}), dict) else {}
            targeted_support = str(targeted.get("targeted_decision_support", "")).strip().lower()
            no_hard = bool(green >= -0.04 and rad >= -0.04)
            if not no_hard:
                return False
            if primary_gain > 0.0 or targeted_support == "positive":
                return True
            if bool((entry_info or {}).get("template_revision_needed", False)):
                return True
            if float((entry_info or {}).get("candidate_maturity_score", (entry_info or {}).get("prototype_maturity_score", 0.0)) or 0.0) >= 0.55:
                return True
            return False

        for rid in candidate_existing_rule_ids:
            row = dict(rule_bank_by_id.get(rid, {}))
            if not row or rid in updated_by_id:
                validated_done += 1
                continue
            meta = candidate_meta.get(("existing", rid), {})
            entry_info = candidate_entry_detail.get(rid, {})
            row["status"] = "active"
            row["support_count"] = int(support_map.get(rid, 0))
            row["validation_gain"] = 0.0
            row["rule_family"] = str(meta.get("rule_family", self._infer_rule_family(row)))
            row["candidate_value_score"] = float(meta.get("candidate_value_score", self._candidate_value_score(row)))
            accepted = True
            detail: Dict[str, Any] = {
                "rule_id": rid,
                "source": "existing",
                "validated": False,
                "rule_family": row["rule_family"],
                "candidate_value_score": row["candidate_value_score"],
                "candidate_score_dimensions": dict(meta.get("candidate_score_dimensions", {})),
                "candidate_source": "rule_bank_existing",
                "multi_round_rank_score": float(meta.get("multi_round_rank_score", 0.0)),
                "candidate_gate": dict(entry_info),
            }
            if can_validate and subset_stage1:
                v_stage1 = self.validate_candidate_rule(
                    candidate_rule=row,
                    current_codex=current_codex,
                    samples=subset_stage1,
                    generator=generator,
                    evaluator=evaluator,
                    baseline_metrics=baseline_metrics_stage1,
                    candidate_source="existing",
                    validation_stage="stage1",
                )
                detail["stage1"] = v_stage1
                accepted = bool(v_stage1["accepted"])
                final_v = v_stage1
                if accepted and has_stage2:
                    v_stage2 = self.validate_candidate_rule(
                        candidate_rule=row,
                        current_codex=current_codex,
                        samples=subset_stage2,
                        generator=generator,
                        evaluator=evaluator,
                        baseline_metrics=baseline_metrics_stage2,
                        candidate_source="existing",
                        validation_stage="stage2",
                    )
                    detail["stage2"] = v_stage2
                    accepted = bool(v_stage2["accepted"])
                    final_v = v_stage2
                row["validation_gain"] = float(final_v.get("primary_gain", 0.0))
                accepted, caution_block_reason = self._apply_caution_promotion_guard(
                    accepted=accepted, result=final_v, family=row["rule_family"]
                )
                detail.update(
                    {
                        "accepted": bool(accepted),
                        "primary_gain": float(final_v.get("primary_gain", 0.0)),
                        "metric_gain": dict(final_v.get("metric_gain", {})),
                        "targeted_validation": dict(final_v.get("targeted_validation", {}) or {}),
                        "candidate_score_dimensions": dict(final_v.get("candidate_score_dimensions", {}) or {}),
                        "decision_type": str(final_v.get("decision_type", "")),
                        "decision_reason": str(final_v.get("decision_reason", "")),
                        "baseline_metrics": dict(final_v.get("baseline_metrics", {})),
                        "trial_metrics": dict(final_v.get("trial_metrics", {})),
                        "acceptance_check": dict(final_v.get("acceptance_check", {})),
                        "warnings": list(final_v.get("warnings", []) or []),
                        "distribution_shift": dict(final_v.get("distribution_shift", {}) or {}),
                    }
                )
                if caution_block_reason:
                    detail["caution_block_reason"] = caution_block_reason
                detail["validated"] = True
            validation_details.append(detail)
            if accepted:
                accepted_existing_rule_ids.append(rid)
                updated.append(row)
                updated_by_id[rid] = row
            else:
                rejected_candidate_rule_ids.append(rid)
            validated_done += 1
            stage1_check = (detail.get("stage1") or {}).get("acceptance_check", {}) if isinstance(detail, dict) else {}
            stage2_check = (detail.get("stage2") or {}).get("acceptance_check", {}) if isinstance(detail, dict) else {}
            stage1_txt = ""
            stage2_txt = ""
            if isinstance(stage1_check, dict) and stage1_check:
                stage1_txt = (
                    f" stage1(chex_all={float(stage1_check.get('f1chexbert_all_micro_f1_gain', 0.0)):.3f},"
                    f"radgraph={float(stage1_check.get('radgraph_partial_gain', 0.0)):.3f},"
                    f"green={float(stage1_check.get('green_gain', 0.0)):.3f},"
                    f"ok={bool(stage1_check.get('meets_floor', False)) and bool(stage1_check.get('has_positive', False))})"
                )
            if isinstance(stage2_check, dict) and stage2_check:
                stage2_txt = (
                    f" stage2(chex_all={float(stage2_check.get('f1chexbert_all_micro_f1_gain', 0.0)):.3f},"
                    f"radgraph={float(stage2_check.get('radgraph_partial_gain', 0.0)):.3f},"
                    f"green={float(stage2_check.get('green_gain', 0.0)):.3f},"
                    f"ok={bool(stage2_check.get('meets_floor', False)) and bool(stage2_check.get('has_positive', False))})"
                )
            print(
                f"[MACE-CODEX-UPDATER][VALIDATE] {validated_done}/{total_candidates} "
                f"rule_id={rid} source=existing accepted={accepted} gain={row.get('validation_gain', 0.0):.4f}"
                f"{stage1_txt}{stage2_txt}"
            )

        if allow_shadow_promotion:
            promote_shadow_set = set(promote["promote_shadow_rule_ids"]) | set(content_shadow_backfill_ids)
            shadow_by_id = {
                str(x.get("rule_id", "")).strip(): x
                for x in (curator_output.get("shadow_rule_drafts", []) or [])
                if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
            }
            for rid in candidate_shadow_rule_ids:
                draft = shadow_by_id.get(rid)
                if not draft or rid not in promote_shadow_set or rid in updated_by_id:
                    validated_done += 1
                    continue
                meta = candidate_meta.get(("shadow", rid), {})
                entry_info = candidate_entry_detail.get(rid, {})
                topic = _norm_topic(draft.get("topic", ""))
                row = {
                    "rule_id": rid,
                    "rule_type": "error_correction_rule",
                    "title": str(draft.get("title", topic.replace("_", " ").title() or rid)),
                    "subtype": topic,
                    "instruction": {
                        "do": list(draft.get("DO", []) or []),
                        "dont": list(draft.get("DONT", []) or []),
                        "template_hint": str(draft.get("rationale", "")),
                    },
                    "status": "active",
                    "priority": 0.7,
                    "support_count": int(draft.get("support_count", 0)),
                    "validation_gain": 0.0,
                    "rule_family": str(meta.get("rule_family", self._infer_rule_family(draft))),
                    "candidate_value_score": float(
                        meta.get("candidate_value_score", draft.get("candidate_value_score", self._candidate_value_score(draft)))
                    ),
                }
                accepted = True
                detail = {
                    "rule_id": rid,
                    "source": "shadow",
                    "validated": False,
                    "rule_family": row["rule_family"],
                    "candidate_value_score": row["candidate_value_score"],
                    "candidate_score_dimensions": dict(meta.get("candidate_score_dimensions", {})),
                    "candidate_source": "shadow_rule_drafts",
                    "multi_round_rank_score": float(meta.get("multi_round_rank_score", 0.0)),
                    "candidate_gate": dict(entry_info),
                }
                if can_validate and subset_stage1:
                    v_stage1 = self.validate_candidate_rule(
                        candidate_rule=row,
                        current_codex=current_codex,
                        samples=subset_stage1,
                        generator=generator,
                        evaluator=evaluator,
                        baseline_metrics=baseline_metrics_stage1,
                        candidate_source="shadow",
                        validation_stage="stage1",
                    )
                    detail["stage1"] = v_stage1
                    accepted = bool(v_stage1["accepted"])
                    final_v = v_stage1
                    if accepted and has_stage2:
                        v_stage2 = self.validate_candidate_rule(
                            candidate_rule=row,
                            current_codex=current_codex,
                            samples=subset_stage2,
                            generator=generator,
                            evaluator=evaluator,
                            baseline_metrics=baseline_metrics_stage2,
                            candidate_source="shadow",
                            validation_stage="stage2",
                        )
                        detail["stage2"] = v_stage2
                        accepted = bool(v_stage2["accepted"])
                        final_v = v_stage2
                    row["validation_gain"] = float(final_v.get("primary_gain", 0.0))
                    accepted, caution_block_reason = self._apply_caution_promotion_guard(
                        accepted=accepted, result=final_v, family=row["rule_family"]
                    )
                    detail.update(
                        {
                            "accepted": bool(accepted),
                            "primary_gain": float(final_v.get("primary_gain", 0.0)),
                            "metric_gain": dict(final_v.get("metric_gain", {})),
                            "targeted_validation": dict(final_v.get("targeted_validation", {}) or {}),
                            "candidate_score_dimensions": dict(final_v.get("candidate_score_dimensions", {}) or {}),
                            "decision_type": str(final_v.get("decision_type", "")),
                            "decision_reason": str(final_v.get("decision_reason", "")),
                            "baseline_metrics": dict(final_v.get("baseline_metrics", {})),
                            "trial_metrics": dict(final_v.get("trial_metrics", {})),
                            "acceptance_check": dict(final_v.get("acceptance_check", {})),
                            "warnings": list(final_v.get("warnings", []) or []),
                            "distribution_shift": dict(final_v.get("distribution_shift", {}) or {}),
                        }
                    )
                    if caution_block_reason:
                        detail["caution_block_reason"] = caution_block_reason
                    detail["validated"] = True
                validation_details.append(detail)
                if accepted:
                    accepted_shadow_rule_ids.append(rid)
                    updated.append(row)
                    updated_by_id[rid] = row
                else:
                    state_name = str(((entry_info or {}).get("current_state", ""))).strip().lower()
                    reason_now = str(detail.get("decision_reason", "")).strip().lower()
                    keep_by_state = state_name in {"shadow_high_value_hold", "shadow_promotion_ready"} and (
                        reason_now not in {"rejected_hard_fail_green", "rejected_hard_fail_radgraph", "rejected_metric_floor"}
                    )
                    if _detail_soft_defer(detail) or keep_by_state or _is_worth_cultivating(detail, entry_info):
                        deferred_shadow_rule_ids.append(rid)
                        detail["deferred_shadow"] = True
                        if keep_by_state and (not _detail_soft_defer(detail)):
                            detail["decision_type"] = "defer_keep_shadow"
                            detail["decision_reason"] = "kept_due_to_high_value_hold_state"
                        elif _is_worth_cultivating(detail, entry_info):
                            detail["decision_type"] = "defer_keep_shadow"
                            detail["decision_reason"] = "deferred_high_value_but_noisy"
                    else:
                        rejected_candidate_rule_ids.append(rid)
                validated_done += 1
                stage1_check = (detail.get("stage1") or {}).get("acceptance_check", {}) if isinstance(detail, dict) else {}
                stage2_check = (detail.get("stage2") or {}).get("acceptance_check", {}) if isinstance(detail, dict) else {}
                stage1_txt = ""
                stage2_txt = ""
                if isinstance(stage1_check, dict) and stage1_check:
                    stage1_txt = (
                        f" stage1(chex_all={float(stage1_check.get('f1chexbert_all_micro_f1_gain', 0.0)):.3f},"
                        f"radgraph={float(stage1_check.get('radgraph_partial_gain', 0.0)):.3f},"
                        f"green={float(stage1_check.get('green_gain', 0.0)):.3f},"
                        f"ok={bool(stage1_check.get('meets_floor', False)) and bool(stage1_check.get('has_positive', False))})"
                    )
                if isinstance(stage2_check, dict) and stage2_check:
                    stage2_txt = (
                        f" stage2(chex_all={float(stage2_check.get('f1chexbert_all_micro_f1_gain', 0.0)):.3f},"
                        f"radgraph={float(stage2_check.get('radgraph_partial_gain', 0.0)):.3f},"
                        f"green={float(stage2_check.get('green_gain', 0.0)):.3f},"
                        f"ok={bool(stage2_check.get('meets_floor', False)) and bool(stage2_check.get('has_positive', False))})"
                    )
                print(
                    f"[MACE-CODEX-UPDATER][VALIDATE] {validated_done}/{total_candidates} "
                    f"rule_id={rid} source=shadow accepted={accepted} gain={row.get('validation_gain', 0.0):.4f}"
                    f"{stage1_txt}{stage2_txt}"
                )

        if allow_shadow_promotion:
            prototype_by_id = {
                str(x.get("rule_id", "")).strip(): x
                for x in (curator_output.get("prototype_rule_drafts", []) or [])
                if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
            }
            for rid in candidate_prototype_rule_ids:
                draft = prototype_by_id.get(rid)
                if not draft or rid in updated_by_id:
                    validated_done += 1
                    continue
                meta = candidate_meta.get(("prototype", rid), {})
                entry_info = candidate_entry_detail.get(rid, {})
                topic = _norm_topic(draft.get("topic", ""))
                row = {
                    "rule_id": rid,
                    "rule_type": "error_correction_rule",
                    "title": str(draft.get("title", topic.replace("_", " ").title() or rid)),
                    "subtype": topic,
                    "instruction": {
                        "do": list(draft.get("DO", []) or []),
                        "dont": list(draft.get("DONT", []) or []),
                        "template_hint": str(
                            (draft.get("instruction", {}) or {}).get("boundary_note", draft.get("rationale", ""))
                        ),
                    },
                    # Validate prototype as real candidate behavior instead of pure advisory shadow behavior.
                    "status": "active",
                    "priority": 0.6,
                    "support_count": int(draft.get("support_count", 0)),
                    "validation_gain": 0.0,
                    "rule_family": "content",
                    "candidate_value_score": float(
                        meta.get("candidate_value_score", draft.get("candidate_value_score", self._candidate_value_score(draft)))
                    ),
                    "candidate_source": "prototype_rule_drafts",
                    "synthesis_path": str(draft.get("synthesis_path", "prototype")),
                    "prototype_topic_family": str(draft.get("prototype_topic_family", "")),
                    "candidate_maturity_score": float(draft.get("candidate_maturity_score", draft.get("prototype_maturity_score", 0.0)) or 0.0),
                    "prototype_maturity_score": float(draft.get("prototype_maturity_score", 0.0) or 0.0),
                }
                accepted = False
                detail = {
                    "rule_id": rid,
                    "source": "prototype",
                    "validated": False,
                    "rule_family": row["rule_family"],
                    "candidate_value_score": row["candidate_value_score"],
                    "candidate_score_dimensions": dict(meta.get("candidate_score_dimensions", {})),
                    "candidate_source": "prototype",
                    "multi_round_rank_score": float(meta.get("multi_round_rank_score", 0.0)),
                    "candidate_gate": dict(entry_info),
                    "candidate_maturity_score": float(row.get("candidate_maturity_score", 0.0)),
                    "prototype_maturity_score": float(row.get("prototype_maturity_score", 0.0)),
                    "synthesis_path": str(row.get("synthesis_path", "prototype")),
                }
                if can_validate and subset_stage1:
                    v_stage1 = self.validate_candidate_rule(
                        candidate_rule=row,
                        current_codex=current_codex,
                        samples=subset_stage1,
                        generator=generator,
                        evaluator=evaluator,
                        baseline_metrics=baseline_metrics_stage1,
                        candidate_source="prototype",
                        validation_stage="stage1",
                    )
                    detail["stage1"] = v_stage1
                    accepted = bool(v_stage1["accepted"])
                    final_v = v_stage1
                    if accepted and has_stage2:
                        v_stage2 = self.validate_candidate_rule(
                            candidate_rule=row,
                            current_codex=current_codex,
                            samples=subset_stage2,
                            generator=generator,
                            evaluator=evaluator,
                            baseline_metrics=baseline_metrics_stage2,
                            candidate_source="prototype",
                            validation_stage="stage2",
                        )
                        detail["stage2"] = v_stage2
                        accepted = bool(v_stage2["accepted"])
                        final_v = v_stage2
                    row["validation_gain"] = float(final_v.get("primary_gain", 0.0))
                    detail.update(
                        {
                            "accepted": bool(accepted),
                            "primary_gain": float(final_v.get("primary_gain", 0.0)),
                            "metric_gain": dict(final_v.get("metric_gain", {})),
                            "targeted_validation": dict(final_v.get("targeted_validation", {}) or {}),
                            "candidate_score_dimensions": dict(final_v.get("candidate_score_dimensions", {}) or {}),
                            "decision_type": str(final_v.get("decision_type", "")),
                            "decision_reason": str(final_v.get("decision_reason", "")),
                            "baseline_metrics": dict(final_v.get("baseline_metrics", {})),
                            "trial_metrics": dict(final_v.get("trial_metrics", {})),
                            "acceptance_check": dict(final_v.get("acceptance_check", {})),
                            "warnings": list(final_v.get("warnings", []) or []),
                            "distribution_shift": dict(final_v.get("distribution_shift", {}) or {}),
                        }
                    )
                    detail["validated"] = True
                validation_details.append(detail)
                if accepted:
                    row["status"] = "active"
                    maturity = float(row.get("candidate_maturity_score", row.get("prototype_maturity_score", 0.0)) or 0.0)
                    if maturity < 0.7:
                        detail["accepted_below_maturity_guard"] = True
                        warnings = detail.get("warnings", [])
                        if not isinstance(warnings, list):
                            warnings = []
                        warnings.append("accepted_with_low_maturity_score")
                        detail["warnings"] = warnings
                    accepted_prototype_rule_ids.append(rid)
                    updated.append(row)
                    updated_by_id[rid] = row
                else:
                    worth = self._prototype_soft_defer_decision(result=detail.get("stage2", detail.get("stage1", detail)), candidate_row=draft)
                    if worth or _detail_soft_defer(detail):
                        deferred_prototype_rule_ids.append(rid)
                        detail["deferred_shadow"] = True
                        detail["accepted"] = False
                        detail["decision_type"] = "defer_keep_shadow"
                        detail["decision_reason"] = detail.get("decision_reason", "deferred_high_value_but_noisy") or "deferred_high_value_but_noisy"
                    else:
                        rejected_candidate_rule_ids.append(rid)
                        detail["accepted"] = False
                        detail["decision_type"] = "hard_reject"
                        detail["decision_reason"] = "rejected_after_validation"
                validated_done += 1

        if allow_shadow_promotion:
            promote_evidence_set = set(promote.get("promote_evidence_usage_rule_ids", []))
            evidence_by_id = {
                str(x.get("rule_id", "")).strip(): x
                for x in (curator_output.get("evidence_usage_rule_drafts", []) or [])
                if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
            }
            for rid in candidate_evidence_usage_rule_ids:
                draft = evidence_by_id.get(rid)
                if not draft or rid not in promote_evidence_set or rid in updated_by_id:
                    validated_done += 1
                    continue
                meta = candidate_meta.get(("evidence_usage", rid), {})
                entry_info = candidate_entry_detail.get(rid, {})
                topic = _norm_topic(draft.get("topic", ""))
                row = {
                    "rule_id": rid,
                    "rule_type": "error_correction_rule",
                    "title": str(draft.get("title", topic.replace("_", " ").title() or rid)),
                    "subtype": topic,
                    "instruction": {
                        "do": list(draft.get("DO", []) or []),
                        "dont": list(draft.get("DONT", []) or []),
                        "template_hint": str(draft.get("rationale", "")),
                    },
                    "status": "active",
                    "priority": 0.65,  # keep caution/evidence rules slightly lower by default
                    "support_count": int(draft.get("support_count", 0)),
                    "validation_gain": 0.0,
                    "rule_family": str(meta.get("rule_family", self._infer_rule_family(draft))),
                    "candidate_value_score": float(
                        meta.get("candidate_value_score", draft.get("candidate_value_score", self._candidate_value_score(draft)))
                    ),
                    "candidate_source": "evidence_usage_rule_drafts",
                }
                accepted = True
                detail = {
                    "rule_id": rid,
                    "source": "evidence_usage",
                    "validated": False,
                    "rule_family": row["rule_family"],
                    "candidate_value_score": row["candidate_value_score"],
                    "candidate_score_dimensions": dict(meta.get("candidate_score_dimensions", {})),
                    "candidate_source": "evidence_usage_rule_drafts",
                    "multi_round_rank_score": float(meta.get("multi_round_rank_score", 0.0)),
                    "candidate_gate": dict(entry_info),
                }
                if can_validate and subset_stage1:
                    v_stage1 = self.validate_candidate_rule(
                        candidate_rule=row,
                        current_codex=current_codex,
                        samples=subset_stage1,
                        generator=generator,
                        evaluator=evaluator,
                        baseline_metrics=baseline_metrics_stage1,
                        candidate_source="evidence_usage",
                        validation_stage="stage1",
                    )
                    detail["stage1"] = v_stage1
                    accepted = bool(v_stage1["accepted"])
                    final_v = v_stage1
                    if accepted and has_stage2:
                        v_stage2 = self.validate_candidate_rule(
                            candidate_rule=row,
                            current_codex=current_codex,
                            samples=subset_stage2,
                            generator=generator,
                            evaluator=evaluator,
                            baseline_metrics=baseline_metrics_stage2,
                            candidate_source="evidence_usage",
                            validation_stage="stage2",
                        )
                        detail["stage2"] = v_stage2
                        accepted = bool(v_stage2["accepted"])
                        final_v = v_stage2
                    row["validation_gain"] = float(final_v.get("primary_gain", 0.0))
                    accepted, caution_block_reason = self._apply_caution_promotion_guard(
                        accepted=accepted, result=final_v, family=row["rule_family"]
                    )
                    detail.update(
                        {
                            "accepted": bool(accepted),
                            "primary_gain": float(final_v.get("primary_gain", 0.0)),
                            "metric_gain": dict(final_v.get("metric_gain", {})),
                            "targeted_validation": dict(final_v.get("targeted_validation", {}) or {}),
                            "candidate_score_dimensions": dict(final_v.get("candidate_score_dimensions", {}) or {}),
                            "decision_type": str(final_v.get("decision_type", "")),
                            "decision_reason": str(final_v.get("decision_reason", "")),
                            "baseline_metrics": dict(final_v.get("baseline_metrics", {})),
                            "trial_metrics": dict(final_v.get("trial_metrics", {})),
                            "acceptance_check": dict(final_v.get("acceptance_check", {})),
                            "warnings": list(final_v.get("warnings", []) or []),
                            "distribution_shift": dict(final_v.get("distribution_shift", {}) or {}),
                        }
                    )
                    if caution_block_reason:
                        detail["caution_block_reason"] = caution_block_reason
                    detail["validated"] = True
                validation_details.append(detail)
                if accepted:
                    accepted_evidence_usage_rule_ids.append(rid)
                    updated.append(row)
                    updated_by_id[rid] = row
                else:
                    state_name = str(((entry_info or {}).get("current_state", ""))).strip().lower()
                    reason_now = str(detail.get("decision_reason", "")).strip().lower()
                    keep_by_state = state_name in {"shadow_high_value_hold", "shadow_promotion_ready"} and (
                        reason_now not in {"rejected_hard_fail_green", "rejected_hard_fail_radgraph", "rejected_metric_floor"}
                    )
                    if _detail_soft_defer(detail) or keep_by_state or _is_worth_cultivating(detail, entry_info):
                        deferred_shadow_rule_ids.append(rid)
                        detail["deferred_shadow"] = True
                        if keep_by_state and (not _detail_soft_defer(detail)):
                            detail["decision_type"] = "defer_keep_shadow"
                            detail["decision_reason"] = "kept_due_to_high_value_hold_state"
                        elif _is_worth_cultivating(detail, entry_info):
                            detail["decision_type"] = "defer_keep_shadow"
                            detail["decision_reason"] = "deferred_high_value_but_noisy"
                    else:
                        rejected_candidate_rule_ids.append(rid)
                validated_done += 1
                stage1_check = (detail.get("stage1") or {}).get("acceptance_check", {}) if isinstance(detail, dict) else {}
                stage2_check = (detail.get("stage2") or {}).get("acceptance_check", {}) if isinstance(detail, dict) else {}
                stage1_txt = ""
                stage2_txt = ""
                if isinstance(stage1_check, dict) and stage1_check:
                    stage1_txt = (
                        f" stage1(chex_all={float(stage1_check.get('f1chexbert_all_micro_f1_gain', 0.0)):.3f},"
                        f"radgraph={float(stage1_check.get('radgraph_partial_gain', 0.0)):.3f},"
                        f"green={float(stage1_check.get('green_gain', 0.0)):.3f},"
                        f"ok={bool(stage1_check.get('meets_floor', False)) and bool(stage1_check.get('has_positive', False))})"
                    )
                if isinstance(stage2_check, dict) and stage2_check:
                    stage2_txt = (
                        f" stage2(chex_all={float(stage2_check.get('f1chexbert_all_micro_f1_gain', 0.0)):.3f},"
                        f"radgraph={float(stage2_check.get('radgraph_partial_gain', 0.0)):.3f},"
                        f"green={float(stage2_check.get('green_gain', 0.0)):.3f},"
                        f"ok={bool(stage2_check.get('meets_floor', False)) and bool(stage2_check.get('has_positive', False))})"
                    )
                print(
                    f"[MACE-CODEX-UPDATER][VALIDATE] {validated_done}/{total_candidates} "
                    f"rule_id={rid} source=evidence_usage accepted={accepted} gain={row.get('validation_gain', 0.0):.4f}"
                    f"{stage1_txt}{stage2_txt}"
                )

        # Promotion cap control: limit number of newly added active rules in this round.
        promotion_cap = int(
            max_new_active_rules_per_round
            if max_new_active_rules_per_round is not None
            else self.cfg.max_new_active_rules_per_round
        )
        demoted_by_promotion_cap: List[str] = []
        if promotion_cap > 0:
            promoted_ids = [
                rid
                for rid in (
                    accepted_existing_rule_ids
                    + accepted_shadow_rule_ids
                    + accepted_evidence_usage_rule_ids
                    + accepted_prototype_rule_ids
                )
                if rid in updated_by_id
            ]
            if len(promoted_ids) > promotion_cap:
                ranked_promoted = sorted(
                    promoted_ids,
                    key=lambda rid: (
                        float((updated_by_id.get(rid) or {}).get("validation_gain", 0.0)),
                        float((updated_by_id.get(rid) or {}).get("candidate_value_score", 0.0)),
                        int((updated_by_id.get(rid) or {}).get("support_count", 0)),
                        rid,
                    ),
                    reverse=True,
                )
                keep_ids = set(ranked_promoted[:promotion_cap])
                demoted_by_promotion_cap = [rid for rid in ranked_promoted[promotion_cap:] if rid not in keep_ids]
                if demoted_by_promotion_cap:
                    accepted_existing_rule_ids = [rid for rid in accepted_existing_rule_ids if rid in keep_ids]
                    accepted_shadow_rule_ids = [rid for rid in accepted_shadow_rule_ids if rid in keep_ids]
                    accepted_evidence_usage_rule_ids = [
                        rid for rid in accepted_evidence_usage_rule_ids if rid in keep_ids
                    ]
                    accepted_prototype_rule_ids = [rid for rid in accepted_prototype_rule_ids if rid in keep_ids]
                    rejected_candidate_rule_ids.extend(demoted_by_promotion_cap)
                    for d in validation_details:
                        if not isinstance(d, dict):
                            continue
                        rid = str(d.get("rule_id", "")).strip()
                        if rid in demoted_by_promotion_cap:
                            prev_decision_type = str(d.get("decision_type", "")).strip()
                            prev_decision_reason = str(d.get("decision_reason", "")).strip()
                            prev_accepted = bool(d.get("accepted", False))
                            d["pre_promotion_decision_type"] = prev_decision_type
                            d["pre_promotion_decision_reason"] = prev_decision_reason
                            d["pre_promotion_accepted"] = prev_accepted
                            d["accepted"] = False
                            d["demoted_by_promotion_cap"] = True
                            d["decision_type"] = "demoted_by_promotion_cap"
                            d["decision_reason"] = "accepted_in_validation_but_not_promoted_due_to_round_cap"
                    updated = [row for row in updated if str(row.get("rule_id", "")).strip() not in set(demoted_by_promotion_cap)]
                    for rid in demoted_by_promotion_cap:
                        updated_by_id.pop(rid, None)
                    print(
                        "[MACE-CODEX-UPDATER][PROMOTION-CAP] "
                        f"max_new_active_rules_per_round={promotion_cap} "
                        f"kept={sorted(keep_ids)} demoted={demoted_by_promotion_cap}"
                    )

        # Capacity control: keep only top-N active rules by rank score.
        cap = int(max_active_rules if max_active_rules is not None else self.cfg.max_active_rules)
        active_rows = [r for r in updated if str(r.get("status", "active")) == "active"]
        non_active_rows = [r for r in updated if str(r.get("status", "active")) != "active"]
        for row in active_rows:
            rid = str(row.get("rule_id", "")).strip()
            if "support_count" not in row:
                row["support_count"] = int(support_map.get(rid, 0))
            row["validation_gain"] = float(row.get("validation_gain", 0.0))
        active_sorted = sorted(active_rows, key=self._rule_rank_score, reverse=True)
        capped_active = active_sorted[:cap] if cap > 0 else active_sorted
        kept_ids = {str(r.get("rule_id", "")) for r in capped_active}

        shadow_keep_exclude_ids = set(promote["promote_shadow_rule_ids"]) | set(accepted_shadow_rule_ids)
        rules_to_keep_shadow: List[str] = []
        keep_shadow_reason_by_id: Dict[str, str] = {}
        for x in (curator_output.get("shadow_rule_drafts", []) or []):
            if not isinstance(x, dict):
                continue
            rid = str(x.get("rule_id", "")).strip()
            if (not rid) or (rid in shadow_keep_exclude_ids):
                continue
            topic = str(x.get("topic", "")).strip().lower()
            state_row = _resolve_state_row(rid, topic)
            state_name = str((state_row or {}).get("current_state", "")).strip().lower()
            text_blob = " ".join(
                [
                    str(x.get("topic", "")),
                    str(x.get("title", "")),
                    str(x.get("rationale", "")),
                    " ".join(str(v) for v in (x.get("DO", []) or [])),
                    " ".join(str(v) for v in (x.get("DONT", []) or [])),
                ]
            )
            high_value = self._is_high_value_topic(topic, text_blob)
            if state_name in {"shadow_high_value_hold", "shadow_promotion_ready"}:
                rules_to_keep_shadow.append(rid)
                keep_shadow_reason_by_id[rid] = "kept_for_high_value_multi_round_tracking"
                continue
            if bool((state_row or {}).get("template_revision_needed", False)) and high_value:
                rules_to_keep_shadow.append(rid)
                keep_shadow_reason_by_id[rid] = "kept_for_template_revision"
                continue
            if state_name == "shadow_retired":
                keep_shadow_reason_by_id[rid] = "excluded_due_to_retired_state"
                continue
            rules_to_keep_shadow.append(rid)
            keep_shadow_reason_by_id[rid] = "kept_default_shadow_pool"
        # Deferred shadow candidates should still be kept for future rounds.
        rules_to_keep_shadow.extend([str(x).strip() for x in deferred_shadow_rule_ids if str(x).strip()])
        for rid in [str(x).strip() for x in deferred_shadow_rule_ids if str(x).strip()]:
            keep_shadow_reason_by_id[rid] = keep_shadow_reason_by_id.get(rid, "defer_keep_shadow")
        for rid in [str(x).strip() for x in deferred_prototype_rule_ids if str(x).strip()]:
            rules_to_keep_shadow.append(rid)
            keep_shadow_reason_by_id[rid] = keep_shadow_reason_by_id.get(rid, "defer_keep_shadow")
        for x in (curator_output.get("prototype_rule_drafts", []) or []):
            if not isinstance(x, dict):
                continue
            rid = str(x.get("rule_id", "")).strip()
            if (not rid) or (rid in set(accepted_prototype_rule_ids)):
                continue
            maturity = float(x.get("candidate_maturity_score", x.get("prototype_maturity_score", 0.0)) or 0.0)
            topic = str(x.get("topic", "")).strip().lower()
            state_row = _resolve_state_row(rid, topic)
            high_value = self._is_high_value_topic(topic, " ".join(str(v) for v in (x.get("DO", []) or [])))
            if maturity >= 0.55:
                rules_to_keep_shadow.append(rid)
                keep_shadow_reason_by_id[rid] = keep_shadow_reason_by_id.get(rid, "state_preserved_high_value")
            elif bool((state_row or {}).get("template_revision_needed", False)) and high_value:
                rules_to_keep_shadow.append(rid)
                keep_shadow_reason_by_id[rid] = keep_shadow_reason_by_id.get(rid, "state_preserved_for_template_revision")
        rules_to_keep_evidence_usage = [
            str(x.get("rule_id", "")).strip()
            for x in (curator_output.get("evidence_usage_rule_drafts", []) or [])
            if isinstance(x, dict)
            and str(x.get("rule_id", "")).strip()
            and str(x.get("rule_id", "")).strip() not in set(promote.get("promote_evidence_usage_rule_ids", []))
        ]

        updated_final = capped_active + non_active_rows
        if can_validate and subset_stage1:
            print(
                f"[MACE-CODEX-UPDATER][VALIDATE] done accepted_existing={len(accepted_existing_rule_ids)} "
                f"accepted_shadow={len(accepted_shadow_rule_ids)} "
                f"accepted_evidence_usage={len(accepted_evidence_usage_rule_ids)} "
                f"accepted_prototype={len(accepted_prototype_rule_ids)} "
                f"rejected={len(rejected_candidate_rule_ids)}"
            )
        decision_type_counter = Counter(
            str((d or {}).get("decision_type", "")).strip()
            for d in validation_details
            if isinstance(d, dict) and str((d or {}).get("decision_type", "")).strip()
        )
        decision_reason_counter = Counter(
            str((d or {}).get("decision_reason", "")).strip()
            for d in validation_details
            if isinstance(d, dict) and str((d or {}).get("decision_reason", "")).strip()
        )
        not_entered_candidates = [
            {"rule_id": rid, **info}
            for rid, info in candidate_entry_detail.items()
            if isinstance(info, dict) and (not bool(info.get("entered", False)))
        ]
        entered_candidates = [
            {"rule_id": rid, **info}
            for rid, info in candidate_entry_detail.items()
            if isinstance(info, dict) and bool(info.get("entered", False))
        ]
        gate_summary = {
            "entered_via_single_round_support_gate": int(
                sum(1 for x in entered_candidates if bool(x.get("entered_via_single_round_support_gate", False)))
            ),
            "entered_via_bootstrap_high_value_gate": int(
                sum(1 for x in entered_candidates if bool(x.get("entered_via_bootstrap_high_value_gate", False)))
            ),
            "entered_via_multi_round_state_gate": int(
                sum(1 for x in entered_candidates if bool(x.get("entered_via_multi_round_state_gate", False)))
            ),
        }
        cross_round_priority_rows: List[Dict[str, Any]] = []
        for (src, rid), meta in candidate_meta.items():
            cross_round_priority_rows.append(
                {
                    "rule_id": rid,
                    "source": src,
                    "multi_round_rank_score": float(meta.get("multi_round_rank_score", 0.0)),
                    "candidate_value_score": float(meta.get("candidate_value_score", 0.0)),
                    "support_count": int(meta.get("support_count", 0)),
                    "state": str((meta.get("state_row", {}) or {}).get("current_state", "")),
                }
            )
        cross_round_priority_rows = sorted(
            cross_round_priority_rows,
            key=lambda x: (float(x.get("multi_round_rank_score", 0.0)), float(x.get("candidate_value_score", 0.0)), int(x.get("support_count", 0))),
            reverse=True,
        )
        template_revision_queue = sorted(
            [
                {
                    "rule_id": str(rid),
                    "topic": str(info.get("topic", "") or ""),
                    "template_revision_needed": bool(info.get("template_revision_needed", False)),
                    "template_revision_priority": float(info.get("template_revision_priority", 0.0)),
                    "template_revision_reason": str(info.get("template_revision_reason", "") or ""),
                    "current_state": str(info.get("current_state", "") or ""),
                    "last_decision_type": str(info.get("last_decision_type", "") or ""),
                    "last_decision_reason": str(info.get("last_decision_reason", "") or ""),
                }
                for rid, info in state_rules_by_id.items()
                if isinstance(info, dict) and bool(info.get("template_revision_needed", False))
            ],
            key=lambda x: (float(x.get("template_revision_priority", 0.0)), str(x.get("rule_id", ""))),
            reverse=True,
        )
        return {
            "candidate_existing_rule_ids": candidate_existing_rule_ids,
            "candidate_shadow_rule_ids": candidate_shadow_rule_ids,
            "candidate_evidence_usage_rule_ids": candidate_evidence_usage_rule_ids,
            "candidate_prototype_rule_ids": candidate_prototype_rule_ids,
            "candidate_novel_rule_ids": sorted(
                set(candidate_shadow_rule_ids + candidate_evidence_usage_rule_ids + candidate_prototype_rule_ids)
            ),
            "accepted_existing_rule_ids": sorted(set(accepted_existing_rule_ids)),
            "accepted_shadow_rule_ids": sorted(set(accepted_shadow_rule_ids)),
            "accepted_evidence_usage_rule_ids": sorted(set(accepted_evidence_usage_rule_ids)),
            "accepted_prototype_rule_ids": sorted(set(accepted_prototype_rule_ids)),
            "accepted_novel_rule_ids": sorted(
                set(accepted_shadow_rule_ids + accepted_evidence_usage_rule_ids + accepted_prototype_rule_ids)
            ),
            "rejected_candidate_rule_ids": sorted(set(rejected_candidate_rule_ids)),
            "deferred_shadow_rule_ids": sorted(set(deferred_shadow_rule_ids)),
            "deferred_prototype_rule_ids": sorted(set(deferred_prototype_rule_ids)),
            "validation_details": validation_details,
            "content_shadow_backfill_ids": content_shadow_backfill_ids,
            "rules_to_strengthen": strengthen["rules_to_strengthen"],
            "existing_rule_revision_candidates": existing_rule_revision_candidates,
            "applied_existing_rule_revisions": applied_existing_rule_revisions,
            "existing_rule_revision_summary": {
                "num_candidates": int(len(existing_rule_revision_candidates)),
                "num_applied": int(len(applied_existing_rule_revisions)),
            },
            "rules_to_keep_shadow": sorted(set(rules_to_keep_shadow)),
            "rules_to_keep_evidence_usage": sorted(set(rules_to_keep_evidence_usage)),
            "rules_to_defer": strengthen["rules_to_defer"],
            "max_new_active_rules_per_round": promotion_cap,
            "demoted_by_promotion_cap": sorted(set(demoted_by_promotion_cap)),
            "max_active_rules": cap,
            "final_active_rule_ids": sorted(kept_ids),
            "updated_codex_draft": updated_final,
            "allow_shadow_promotion": bool(allow_shadow_promotion),
            "validation_stage1_size": len(subset_stage1),
            "validation_subset_size": len(subset_stage2),
            "validation_enabled": bool(can_validate and subset_stage1),
            "decision_type_summary": dict(decision_type_counter),
            "decision_reason_summary": dict(decision_reason_counter),
            "candidate_selection_summary": {
                "entered_candidates": entered_candidates,
                "not_entered_candidates": not_entered_candidates[:64],
            },
            "validation_candidate_gate_summary": {
                "entered_via_single_round_support_gate": int(gate_summary["entered_via_single_round_support_gate"]),
                "entered_via_bootstrap_high_value_gate": int(gate_summary["entered_via_bootstrap_high_value_gate"]),
                "entered_via_multi_round_state_gate": int(gate_summary["entered_via_multi_round_state_gate"]),
            },
            "cross_round_priority_summary": {
                "top_candidates": cross_round_priority_rows[:32],
            },
            "state_transition_summary": (rule_state or {}).get("transition_summary", {}) if isinstance(rule_state, dict) else {},
            "template_revision_queue": template_revision_queue,
            "keep_shadow_reason_by_id": keep_shadow_reason_by_id,
            "template_proposals": self._collect_template_proposals(rule_state or {}),
        }

    @staticmethod
    def _coerce_rule_schema(row: Dict[str, Any]) -> Dict[str, Any]:
        rid = str(row.get("rule_id", "")).strip()
        title = str(row.get("title", rid)).strip() or rid
        subtype = str(row.get("subtype", row.get("topic", ""))).strip()
        scope = row.get("scope", {})
        if not isinstance(scope, dict):
            scope = {}
        conditions = row.get("conditions", {})
        if not isinstance(conditions, dict):
            conditions = {}
        instruction = row.get("instruction", {})
        if not isinstance(instruction, dict):
            instruction = {}
        summary_text = str(instruction.get("summary", row.get("summary", ""))).strip()
        template_hint = str(instruction.get("template_hint", "")).strip()
        if not template_hint and summary_text:
            template_hint = summary_text
        do_list = instruction.get("do", row.get("DO", []))
        dont_list = instruction.get("dont", row.get("DONT", []))
        if not isinstance(do_list, list):
            do_list = [str(do_list)] if str(do_list).strip() else []
        if not isinstance(dont_list, list):
            dont_list = [str(dont_list)] if str(dont_list).strip() else []

        evidence = row.get("evidence", {})
        if not isinstance(evidence, dict):
            evidence = {}
        lifecycle = row.get("lifecycle", {})
        if not isinstance(lifecycle, dict):
            lifecycle = {}
        score = row.get("score", {})
        if not isinstance(score, dict):
            score = {}

        return {
            "rule_id": rid,
            "rule_type": row.get("rule_type", "error_correction_rule"),
            "subtype": subtype,
            "title": title,
            "priority": float(row.get("priority", 0.7)),
            "status": row.get("status", "active"),
            "version": int(row.get("version", 1)),
            "scope": scope,
            "conditions": conditions,
            "instruction": {
                "do": [str(x) for x in do_list],
                "dont": [str(x) for x in dont_list],
                "summary": summary_text,
                "template_hint": template_hint,
            },
            "error_patterns": row.get("error_patterns", []),
            "evidence": {
                "created_from_cases": evidence.get("created_from_cases", []),
                "support": int(evidence.get("support", 0)),
                "success": int(evidence.get("success", 0)),
                "failure": int(evidence.get("failure", 0)),
            },
            "score": {
                "confidence": float(score.get("confidence", 0.6)),
                "impact_delta_f1": float(score.get("impact_delta_f1", 0.0)),
                "hallucination_reduction": float(score.get("hallucination_reduction", 0.0)),
            },
            "lifecycle": {
                "created_at": lifecycle.get("created_at", utc_now_iso()),
                "updated_at": lifecycle.get("updated_at", utc_now_iso()),
                "expires_at": lifecycle.get("expires_at"),
                "owner": lifecycle.get("owner", "mace_codex_updater"),
            },
            "noncompliance_count": int(row.get("noncompliance_count", evidence.get("noncompliance_count", 0)) or 0),
            "needs_strengthening": bool(row.get("needs_strengthening", False)),
            "needs_clarification": bool(row.get("needs_clarification", False)),
            "priority_boost_count": int(row.get("priority_boost_count", evidence.get("priority_boost_count", 0)) or 0),
        }

    def build_next_codex(
        self,
        *,
        current_codex: ClinicalCodex,
        codex_update_plan: Dict[str, Any],
        next_version: str | None = None,
    ) -> ClinicalCodex:
        rows = codex_update_plan.get("updated_codex_draft", [])
        if not isinstance(rows, list):
            rows = []

        normalized_rules: List[Rule] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            rid = str(row.get("rule_id", "")).strip()
            if not rid:
                continue
            try:
                normalized_rules.append(Rule.from_dict(self._coerce_rule_schema(row)))
            except Exception:
                continue

        version = next_version
        if not version:
            raw = str(current_codex.version or "v0").lstrip("v")
            try:
                version = f"v{int(raw) + 1}"
            except Exception:
                version = "v1"

        meta = dict(current_codex.meta or {})
        meta["updated_at"] = utc_now_iso()
        meta.setdefault("owner", "mace_codex_updater")
        return ClinicalCodex(version=version, meta=meta, rules=normalized_rules)

# Backward-compatible aliases.
CodexUpdaterConfig = CodexUpdaterConfig
CodexUpdater = CodexUpdater





