from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from mace.rule_selection import get_case_key, get_rule_id, get_rule_priority, get_rule_title


DRAFT_TEXT_FIELDS: List[str] = [
    "pred_report",
    "prediction",
    "generated_report",
    "report",
    "output",
    "text",
    "draft_report",
]

GUARDRAIL_KEYWORDS: List[str] = [
    "guardrail",
    "consistency",
    "contradiction",
    "normal-template",
    "normal template",
    "unsupported",
    "scope",
    "format",
    "findings--impression",
    "findings-impression",
]


def _ensure_rule_id(rule: Any) -> str:
    rid = get_rule_id(rule)
    if not rid and isinstance(rule, dict):
        rid = str(rule.get("name", "") or "").strip()
    return rid


def _stringify_scope(scope: Any) -> str:
    if isinstance(scope, list):
        return ", ".join(str(x).strip() for x in scope if str(x).strip())
    if isinstance(scope, dict):
        return json.dumps(scope, ensure_ascii=False, sort_keys=True)
    return str(scope or "").strip()


def load_active_rules(codex_path: str | Path) -> List[Dict[str, Any]]:
    path = Path(codex_path)
    data = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(data, list):
        rules = data
    elif isinstance(data, dict) and isinstance(data.get("rules"), list):
        rules = data["rules"]
    elif isinstance(data, dict) and isinstance(data.get("active_rules"), list):
        rules = data["active_rules"]
    elif isinstance(data, dict) and isinstance(data.get("codex"), dict) and isinstance(data["codex"].get("rules"), list):
        rules = data["codex"]["rules"]
    elif isinstance(data, dict) and isinstance(data.get("playbook"), dict) and isinstance(data["playbook"].get("rules"), list):
        rules = data["playbook"]["rules"]
    else:
        raise ValueError(f"Cannot find rules list in codex: {path}")

    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for raw_rule in rules:
        if not isinstance(raw_rule, dict):
            continue
        status = str(raw_rule.get("status", "active") or "active").strip().lower()
        if status not in {"active", "accepted", "enabled"}:
            continue
        rid = _ensure_rule_id(raw_rule)
        if not rid or rid in seen:
            continue
        seen.add(rid)
        row = dict(raw_rule)
        row["rule_id"] = rid
        out.append(row)
    return out


def rule_to_text(rule: Dict[str, Any], fields: Iterable[str] | None = None) -> str:
    selected_fields = [str(x).strip().lower() for x in (fields or ["title", "subtype", "scope", "instruction"]) if str(x).strip()]
    lines: List[str] = []
    if "title" in selected_fields:
        lines.append(f"Title: {str(rule.get('title', '') or '').strip()}")
    if "subtype" in selected_fields:
        lines.append(f"Subtype: {str(rule.get('subtype', '') or '').strip()}")
    if "scope" in selected_fields:
        lines.append(f"Scope: {_stringify_scope(rule.get('scope', ''))}")
    if "instruction" in selected_fields:
        instruction = rule.get("instruction", "")
        if isinstance(instruction, dict):
            instr_text = (
                str(instruction.get("template_hint", "") or "").strip()
                or str(instruction.get("summary", "") or "").strip()
                or "; ".join(str(x).strip() for x in instruction.get("do", []) if str(x).strip())
            )
        else:
            instr_text = str(instruction or "").strip()
        if not instr_text:
            instr_text = str(rule.get("text", "") or rule.get("rule", "") or "").strip()
        lines.append(f"Instruction: {instr_text}")
    return "\n".join(line for line in lines if line.strip()).strip()


def get_first_draft_text(obj: Dict[str, Any], preferred: str = "") -> str:
    if preferred:
        val = obj.get(preferred)
        if val:
            return str(val)
    for key in DRAFT_TEXT_FIELDS:
        val = obj.get(key)
        if val:
            return str(val)
    nested = obj.get("result")
    if isinstance(nested, dict):
        for key in DRAFT_TEXT_FIELDS:
            val = nested.get(key)
            if val:
                return str(val)
    return ""


def load_draft_reports(
    path: str | Path,
    *,
    case_id_field: str = "case_id",
    draft_text_field: str = "",
) -> Dict[str, str]:
    rows = Path(path).read_text(encoding="utf-8").splitlines()
    out: Dict[str, str] = {}
    for line in rows:
        s = line.strip()
        if not s:
            continue
        row = json.loads(s)
        if not isinstance(row, dict):
            continue
        case_id = str(row.get(case_id_field, "") or "").strip()
        if not case_id:
            case_id = get_case_key(row)
        if not case_id:
            continue
        text = get_first_draft_text(row, preferred=draft_text_field).strip()
        out[case_id] = text
    return out


def is_guardrail_rule(rule: Dict[str, Any]) -> bool:
    text = " ".join(
        [
            str(rule.get("rule_id", "") or ""),
            str(rule.get("title", "") or ""),
            str(rule.get("subtype", "") or ""),
            str(rule.get("instruction", "") or ""),
        ]
    ).lower()
    return any(keyword in text for keyword in GUARDRAIL_KEYWORDS)


def sort_rule_dicts_by_priority(rules: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(list(rules or []), key=lambda r: (-float(get_rule_priority(r)), str(_ensure_rule_id(r))))


def build_rule_score_map(rules: List[Dict[str, Any]], scores: List[float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for rule, score in zip(rules, scores):
        rid = _ensure_rule_id(rule)
        if rid:
            out[rid] = float(score)
    return out


def build_ranked_rule_payloads(
    rules: List[Dict[str, Any]],
    scores: List[float],
    order: List[int],
) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    for rank, idx in enumerate(order, start=1):
        rule = rules[idx]
        payloads.append(
            {
                "rule_id": _ensure_rule_id(rule),
                "score": float(scores[idx]),
                "rank": rank,
                "title": get_rule_title(rule),
            }
        )
    return payloads



