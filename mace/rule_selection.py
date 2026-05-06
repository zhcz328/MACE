from __future__ import annotations

import random
from typing import Any, Dict, Iterable, List


def get_case_key(sample: Any) -> str:
    if hasattr(sample, "case_id"):
        value = str(getattr(sample, "case_id", "") or "").strip()
        if value:
            return value
    if hasattr(sample, "context"):
        ctx = getattr(sample, "context", None)
        if ctx is not None and hasattr(ctx, "case_id"):
            value = str(getattr(ctx, "case_id", "") or "").strip()
            if value:
                return value
    if isinstance(sample, dict):
        for key in ("case_id", "study_id", "id"):
            value = str(sample.get(key, "") or "").strip()
            if value:
                return value
        ctx = sample.get("context", {})
        if isinstance(ctx, dict):
            for key in ("case_id", "study_id", "id"):
                value = str(ctx.get(key, "") or "").strip()
                if value:
                    return value
    return ""


def get_rule_id(rule: Any) -> str:
    if hasattr(rule, "rule_id"):
        value = str(getattr(rule, "rule_id", "") or "").strip()
        if value:
            return value
    if hasattr(rule, "id"):
        value = str(getattr(rule, "id", "") or "").strip()
        if value:
            return value
    if isinstance(rule, dict):
        for key in ("rule_id", "id"):
            value = str(rule.get(key, "") or "").strip()
            if value:
                return value
    return ""


def get_rule_title(rule: Any) -> str:
    if hasattr(rule, "title"):
        value = str(getattr(rule, "title", "") or "").strip()
        if value:
            return value
    if isinstance(rule, dict):
        value = str(rule.get("title", "") or "").strip()
        if value:
            return value
    return get_rule_id(rule)


def get_rule_status(rule: Any) -> str:
    if hasattr(rule, "status"):
        return str(getattr(rule, "status", "") or "").strip().lower()
    if isinstance(rule, dict):
        return str(rule.get("status", "") or "").strip().lower()
    return ""


def get_rule_priority(rule: Any) -> float:
    if hasattr(rule, "priority"):
        try:
            return float(getattr(rule, "priority", 0.0) or 0.0)
        except Exception:
            return 0.0
    if isinstance(rule, dict):
        try:
            return float(rule.get("priority", 0.0) or 0.0)
        except Exception:
            return 0.0
    return 0.0


def get_rule_instruction_text(rule: Any) -> str:
    instruction = getattr(rule, "instruction", None)
    if isinstance(instruction, dict):
        do = instruction.get("do", [])
        dont = instruction.get("dont", [])
        hint = str(instruction.get("template_hint", "") or instruction.get("summary", "") or "").strip()
    else:
        do = getattr(instruction, "do", []) if instruction is not None else []
        dont = getattr(instruction, "dont", []) if instruction is not None else []
        hint = str(getattr(instruction, "template_hint", "") or "").strip() if instruction is not None else ""
    if isinstance(rule, dict) and not hint:
        hint = str(rule.get("summary", "") or "").strip()
    do_list = [str(x).strip() for x in (do if isinstance(do, list) else [do]) if str(x).strip()]
    dont_list = [str(x).strip() for x in (dont if isinstance(dont, list) else [dont]) if str(x).strip()]
    parts: List[str] = []
    if hint:
        parts.append(hint)
    if do_list:
        parts.append("DO: " + "; ".join(do_list))
    if dont_list:
        parts.append("DONT: " + "; ".join(dont_list))
    return " ".join(parts).strip()


def sort_rules_by_priority(rules: Iterable[Any]) -> List[Any]:
    return sorted(
        list(rules or []),
        key=lambda r: (-float(get_rule_priority(r)), get_rule_id(r)),
    )


def load_retrieved_rules(path: str) -> dict[str, list[str]]:
    import json
    from pathlib import Path

    p = Path(str(path or "").strip())
    if not p.exists():
        raise FileNotFoundError(f"Retrieved rules JSONL not found: {p}")
    out: dict[str, list[str]] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        row = json.loads(s)
        if not isinstance(row, dict):
            continue
        key = get_case_key(row)
        if not key:
            continue
        ids = (
            row.get("selected_rule_ids")
            or row.get("retrieved_rule_ids")
            or row.get("rule_ids")
            or []
        )
        if not isinstance(ids, list):
            ids = []
        ordered: list[str] = []
        seen: set[str] = set()
        for item in ids:
            rid = str(item).strip()
            if not rid or rid in seen:
                continue
            seen.add(rid)
            ordered.append(rid)
        out[key] = ordered
    return out


def select_rules_for_case(
    active_rules: List[Any],
    sample: Any,
    args: Any,
    retrieved_map: dict[str, list[str]] | None,
    case_index: int,
) -> tuple[list[Any], bool]:
    rules = list(active_rules or [])
    mode = str(getattr(args, "rule_selection", "all") or "all").strip().lower()
    top_k = int(getattr(args, "rule_top_k", 0) or 0)
    top_k = top_k if top_k > 0 else len(rules)
    sorted_rules = sort_rules_by_priority(rules)

    if mode == "all" or not rules:
        return rules, False

    if mode == "retrieved":
        key = get_case_key(sample)
        selected_ids: list[str] = []
        if isinstance(retrieved_map, dict) and key:
            raw_ids = retrieved_map.get(key, []) or []
            if isinstance(raw_ids, list):
                selected_ids = [str(x).strip() for x in raw_ids if str(x).strip()]
        if selected_ids:
            by_id = {get_rule_id(r): r for r in rules}
            selected: list[Any] = []
            seen: set[str] = set()
            for rid in selected_ids:
                if rid in seen or rid not in by_id:
                    continue
                seen.add(rid)
                selected.append(by_id[rid])
            if selected:
                return selected[:top_k], False
        return [], True

    if mode == "random":
        seed = int(getattr(args, "rule_selection_seed", 0) or 0)
        rnd = random.Random(seed + int(case_index))
        pool = list(rules)
        rnd.shuffle(pool)
        selected = pool[: min(top_k, len(pool))]
        return selected, False

    raise ValueError(f"Unsupported --rule-selection value: {mode}")
