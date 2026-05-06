from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
import json


STATE_NEW = "shadow_new"
STATE_TRACKING = "shadow_tracking"
STATE_HIGH_VALUE_HOLD = "shadow_high_value_hold"
STATE_PROMOTION_READY = "shadow_promotion_ready"
STATE_ACTIVE = "active"
STATE_RETIRED = "shadow_retired"


@dataclass
class RuleStateManagerConfig:
    promotion_support_threshold: int = 8
    promotion_rounds_threshold: int = 3
    retire_rounds_without_signal: int = 4
    high_value_hold_min_rounds: int = 2
    hard_fail_retire_threshold: int = 3


def _empty_rule_state(*, rule_id: str, topic: str, round_idx: int) -> Dict[str, Any]:
    return {
        "rule_id": str(rule_id),
        "topic": str(topic),
        "first_seen_round": int(round_idx),
        "last_seen_round": int(round_idx),
        "rounds_observed": 0,
        "cumulative_support": 0,
        "recent_support": 0,
        "promotion_candidate_count": 0,
        "accept_count": 0,
        "defer_count": 0,
        "reject_count": 0,
        "keep_shadow_count": 0,
        "cumulative_primary_gain_sum": 0.0,
        "cumulative_primary_gain_mean": 0.0,
        "cumulative_primary_gain_std": 0.0,
        "cumulative_f1_gain_mean": 0.0,
        "cumulative_green_gain_mean": 0.0,
        "hard_fail_count": 0,
        "soft_accept_count": 0,
        "soft_defer_count": 0,
        "template_revision_needed": False,
        "template_revision_priority": 0.0,
        "template_revision_reason": "",
        "prototype_count": 0,
        "prototype_defer_count": 0,
        "prototype_accept_count": 0,
        "candidate_maturity_sum": 0.0,
        "candidate_maturity_mean": 0.0,
        "prototype_maturity_sum": 0.0,
        "prototype_maturity_mean": 0.0,
        "template_proposal_ready": False,
        "template_proposal_reason": "",
        "common_failure_boundaries": [],
        "current_state": STATE_NEW,
        "state_history": [{"round": int(round_idx), "state": STATE_NEW, "reason": "first_seen"}],
    }


def _safe_float(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return 0.0


def _safe_int(v: Any) -> int:
    try:
        return int(v)
    except Exception:
        return 0


class RuleStateManager:
    def __init__(self, cfg: RuleStateManagerConfig | None = None):
        self.cfg = cfg or RuleStateManagerConfig()

    def load(self, path: str | Path) -> Dict[str, Any]:
        p = Path(path)
        if not p.exists():
            return {"meta": {}, "rules": {}}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {"meta": {}, "rules": {}}

    def save(self, path: str | Path, state: Dict[str, Any]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def _decision_fields(self, detail: Dict[str, Any]) -> tuple[str, str, float, float, float]:
        decision_type = str(detail.get("decision_type", "")).strip()
        decision_reason = str(detail.get("decision_reason", "")).strip()
        gain = _safe_float(detail.get("primary_gain", 0.0))
        metric_gain = detail.get("metric_gain", {}) if isinstance(detail.get("metric_gain", {}), dict) else {}
        f1_gain = _safe_float(metric_gain.get("f1chexbert_all_micro_f1", 0.0))
        green_gain = _safe_float(metric_gain.get("green", 0.0))
        return decision_type, decision_reason, gain, f1_gain, green_gain

    def _transition_state(self, row: Dict[str, Any], *, round_idx: int, high_value: bool) -> tuple[str, str]:
        current = str(row.get("current_state", STATE_NEW))
        rounds_observed = _safe_int(row.get("rounds_observed", 0))
        cumulative_support = _safe_int(row.get("cumulative_support", 0))
        accept_count = _safe_int(row.get("accept_count", 0))
        defer_count = _safe_int(row.get("defer_count", 0))
        reject_count = _safe_int(row.get("reject_count", 0))
        hard_fail_count = _safe_int(row.get("hard_fail_count", 0))
        last_seen_round = _safe_int(row.get("last_seen_round", round_idx))
        rounds_silence = max(0, int(round_idx) - int(last_seen_round))

        if accept_count > 0:
            return STATE_ACTIVE, "accepted_into_codex"
        if hard_fail_count >= int(self.cfg.hard_fail_retire_threshold):
            return STATE_RETIRED, "hard_fail_threshold_reached"
        if rounds_silence >= int(self.cfg.retire_rounds_without_signal):
            return STATE_RETIRED, "inactive_for_multiple_rounds"
        if (
            cumulative_support >= int(self.cfg.promotion_support_threshold)
            and rounds_observed >= int(self.cfg.promotion_rounds_threshold)
            and reject_count <= max(1, defer_count)
        ):
            return STATE_PROMOTION_READY, "multi_round_support_and_stability"
        if high_value and rounds_observed >= int(self.cfg.high_value_hold_min_rounds) and reject_count == 0:
            return STATE_HIGH_VALUE_HOLD, "high_value_hold_for_more_evidence"
        if current == STATE_NEW:
            return STATE_TRACKING, "seen_in_multiple_rounds"
        return STATE_TRACKING, "tracking"

    def update_from_round(
        self,
        *,
        state: Dict[str, Any],
        round_idx: int,
        curator_output: Dict[str, Any],
        codex_update_plan: Dict[str, Any],
    ) -> Dict[str, Any]:
        rules_by_id = state.setdefault("rules", {})
        validation_details = codex_update_plan.get("validation_details", []) or []
        shadow_rows = curator_output.get("shadow_rule_drafts", []) or []
        evidence_usage_rows = curator_output.get("evidence_usage_rule_drafts", []) or []
        prototype_rows = curator_output.get("prototype_rule_drafts", []) or []
        shadow_by_id = {
            str(x.get("rule_id", "")).strip(): x
            for x in shadow_rows
            if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
        }
        evidence_usage_by_id = {
            str(x.get("rule_id", "")).strip(): x
            for x in evidence_usage_rows
            if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
        }
        prototype_by_id = {
            str(x.get("rule_id", "")).strip(): x
            for x in prototype_rows
            if isinstance(x, dict) and str(x.get("rule_id", "")).strip()
        }
        accepted_ids = set(str(x).strip() for x in (codex_update_plan.get("accepted_shadow_rule_ids", []) or []))
        accepted_evidence_ids = set(
            str(x).strip() for x in (codex_update_plan.get("accepted_evidence_usage_rule_ids", []) or [])
        )
        accepted_proto_ids = set(str(x).strip() for x in (codex_update_plan.get("accepted_prototype_rule_ids", []) or []))
        deferred_ids = set(str(x).strip() for x in (codex_update_plan.get("deferred_shadow_rule_ids", []) or []))
        deferred_proto_ids = set(str(x).strip() for x in (codex_update_plan.get("deferred_prototype_rule_ids", []) or []))
        rejected_ids = set(str(x).strip() for x in (codex_update_plan.get("rejected_candidate_rule_ids", []) or []))
        keep_ids = set(str(x).strip() for x in (codex_update_plan.get("rules_to_keep_shadow", []) or []))
        candidate_proto_ids = set(str(x).strip() for x in (codex_update_plan.get("candidate_prototype_rule_ids", []) or []))

        details_by_id = {
            str(d.get("rule_id", "")).strip(): d
            for d in validation_details
            if isinstance(d, dict) and str(d.get("rule_id", "")).strip()
        }

        touched_ids = (
            set(shadow_by_id.keys())
            | set(evidence_usage_by_id.keys())
            | set(prototype_by_id.keys())
            | set(details_by_id.keys())
            | accepted_ids
            | accepted_evidence_ids
            | accepted_proto_ids
            | deferred_ids
            | deferred_proto_ids
            | keep_ids
            | rejected_ids
            | candidate_proto_ids
        )

        for rid in touched_ids:
            draft = shadow_by_id.get(rid, {})
            if (not isinstance(draft, dict)) or (not draft):
                draft = evidence_usage_by_id.get(rid, {})
            if (not isinstance(draft, dict)) or (not draft):
                draft = prototype_by_id.get(rid, {})
            topic = str((draft or {}).get("topic", ""))
            row = rules_by_id.get(rid) or _empty_rule_state(rule_id=rid, topic=topic, round_idx=round_idx)
            row["last_seen_round"] = int(round_idx)
            row["rounds_observed"] = _safe_int(row.get("rounds_observed", 0)) + 1
            support_count = _safe_int((draft or {}).get("support_count", 0))
            row["recent_support"] = int(support_count)
            row["cumulative_support"] = _safe_int(row.get("cumulative_support", 0)) + int(support_count)
            if topic:
                row["topic"] = topic
            detail = details_by_id.get(rid, {})
            decision_type, decision_reason, gain, f1_gain, green_gain = self._decision_fields(detail)
            if detail:
                row["promotion_candidate_count"] = _safe_int(row.get("promotion_candidate_count", 0)) + 1
            if rid in accepted_ids:
                row["accept_count"] = _safe_int(row.get("accept_count", 0)) + 1
            if rid in accepted_evidence_ids:
                row["accept_count"] = _safe_int(row.get("accept_count", 0)) + 1
            if rid in accepted_proto_ids:
                row["prototype_accept_count"] = _safe_int(row.get("prototype_accept_count", 0)) + 1
                row["accept_count"] = _safe_int(row.get("accept_count", 0)) + 1
            if rid in deferred_ids:
                row["defer_count"] = _safe_int(row.get("defer_count", 0)) + 1
            if rid in deferred_proto_ids:
                row["prototype_defer_count"] = _safe_int(row.get("prototype_defer_count", 0)) + 1
                row["defer_count"] = _safe_int(row.get("defer_count", 0)) + 1
            if rid in rejected_ids:
                row["reject_count"] = _safe_int(row.get("reject_count", 0)) + 1
            if rid in keep_ids:
                row["keep_shadow_count"] = _safe_int(row.get("keep_shadow_count", 0)) + 1
            detail_source = str((detail or {}).get("source", "")).strip().lower()
            is_prototype_path = bool(
                rid in candidate_proto_ids
                or rid in deferred_proto_ids
                or rid in accepted_proto_ids
                or detail_source == "prototype"
            )
            if is_prototype_path:
                row["prototype_count"] = _safe_int(row.get("prototype_count", 0)) + 1
            candidate_maturity = _safe_float(
                (draft or {}).get(
                    "candidate_maturity_score",
                    (draft or {}).get("prototype_maturity_score", 0.0),
                )
            )
            if candidate_maturity > 0.0:
                row["candidate_maturity_sum"] = _safe_float(row.get("candidate_maturity_sum", 0.0)) + candidate_maturity
                cand_n = max(1, _safe_int(row.get("promotion_candidate_count", 0)))
                row["candidate_maturity_mean"] = _safe_float(row.get("candidate_maturity_sum", 0.0)) / float(cand_n)
            proto_maturity = _safe_float((draft or {}).get("prototype_maturity_score", 0.0))
            if is_prototype_path and proto_maturity > 0.0:
                row["prototype_maturity_sum"] = _safe_float(row.get("prototype_maturity_sum", 0.0)) + proto_maturity
                proto_n = max(1, _safe_int(row.get("prototype_count", 0)))
                row["prototype_maturity_mean"] = _safe_float(row.get("prototype_maturity_sum", 0.0)) / float(proto_n)
            if isinstance((draft or {}).get("common_failure_boundaries", []), list):
                row["common_failure_boundaries"] = list((draft or {}).get("common_failure_boundaries", []) or [])

            row["cumulative_primary_gain_sum"] = _safe_float(row.get("cumulative_primary_gain_sum", 0.0)) + gain
            n = max(1, _safe_int(row.get("promotion_candidate_count", 0)))
            row["cumulative_primary_gain_mean"] = _safe_float(row.get("cumulative_primary_gain_sum", 0.0)) / float(n)
            row["cumulative_f1_gain_mean"] = (
                (_safe_float(row.get("cumulative_f1_gain_mean", 0.0)) * float(max(0, n - 1)) + f1_gain) / float(n)
            )
            row["cumulative_green_gain_mean"] = (
                (_safe_float(row.get("cumulative_green_gain_mean", 0.0)) * float(max(0, n - 1)) + green_gain)
                / float(n)
            )
            acc_check = detail.get("acceptance_check", {}) if isinstance(detail.get("acceptance_check", {}), dict) else {}
            if bool(acc_check.get("soft_stage2_shadow_rule_used", False)):
                row["soft_accept_count"] = _safe_int(row.get("soft_accept_count", 0)) + 1
            if bool(acc_check.get("soft_defer_shadow", False)):
                row["soft_defer_count"] = _safe_int(row.get("soft_defer_count", 0)) + 1
            if decision_reason in {"rejected_hard_fail_green", "rejected_hard_fail_radgraph", "rejected_metric_floor"}:
                row["hard_fail_count"] = _safe_int(row.get("hard_fail_count", 0)) + 1

            score_dims = draft.get("candidate_score_dimensions", {}) if isinstance((draft or {}).get("candidate_score_dimensions", {}), dict) else {}
            high_value = _safe_float(score_dims.get("clinical_value_score", 0.0)) >= 2.0
            accepted_all_ids = accepted_ids | accepted_evidence_ids | accepted_proto_ids
            if high_value and (rid in rejected_ids) and (rid not in accepted_all_ids):
                row["template_revision_needed"] = True
                row["template_revision_priority"] = max(
                    _safe_float(row.get("template_revision_priority", 0.0)),
                    0.8 + 0.1 * _safe_int(row.get("defer_count", 0)) + 0.2 * _safe_int(row.get("reject_count", 0)),
                )
                row["template_revision_reason"] = "high_value_topic_with_repeated_reject_or_defer"
            elif high_value and (rid in (deferred_ids | deferred_proto_ids)) and (_safe_int(row.get("defer_count", 0)) >= 2):
                row["template_revision_needed"] = True
                row["template_revision_priority"] = max(
                    _safe_float(row.get("template_revision_priority", 0.0)),
                    0.6 + 0.1 * _safe_int(row.get("defer_count", 0)),
                )
                row["template_revision_reason"] = "high_value_topic_with_unstable_targeted_signal"
            elif rid in accepted_all_ids:
                row["template_revision_needed"] = False
                row["template_revision_priority"] = 0.0
                row["template_revision_reason"] = ""
            if (
                _safe_int(row.get("rounds_observed", 0)) >= 2
                and _safe_int(row.get("cumulative_support", 0)) >= 6
                and _safe_float(row.get("prototype_maturity_mean", 0.0)) >= 0.55
                and _safe_int(row.get("hard_fail_count", 0)) <= 1
            ):
                row["template_proposal_ready"] = True
                row["template_proposal_reason"] = "repeated_prototype_topic_with_stable_boundary"
            if _safe_int(row.get("prototype_count", 0)) <= 0:
                row["prototype_maturity_sum"] = 0.0
                row["prototype_maturity_mean"] = 0.0
            new_state, reason = self._transition_state(row, round_idx=round_idx, high_value=high_value)
            if str(row.get("current_state", "")) != new_state:
                history = row.get("state_history", [])
                if not isinstance(history, list):
                    history = []
                history.append({"round": int(round_idx), "state": new_state, "reason": reason})
                row["state_history"] = history
            row["current_state"] = new_state
            row["last_decision_type"] = decision_type
            row["last_decision_reason"] = decision_reason
            rules_by_id[rid] = row

        state["meta"] = {
            "last_round": int(round_idx),
            "num_rules": len(rules_by_id),
        }
        return state

