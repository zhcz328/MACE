from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from mace.api_client import call_chat_completions
from mace.codex_store import ClinicalCodexStore
from mace.rule_selection import (
    get_case_key,
    get_rule_id,
    get_rule_instruction_text,
    get_rule_title,
    get_rule_status,
    sort_rules_by_priority,
)
from mace.schema import CaseSample, Rule
from mace.utils import (
    expand_cli_path,
    image_path_to_data_url,
    parse_json_object,
    parse_path_mappings,
    read_jsonl,
    remap_case_row_paths,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, description="Use a VLM/API to select top-k active rules for each CXR case.")
    p.add_argument("--cases", required=True, help="Path to cases jsonl.")
    p.add_argument("--codex", "--playbook", dest="codex", required=True, help="Path to codex json.")
    p.add_argument("--output", required=True, help="Path to output jsonl.")
    p.add_argument("--api-base", default="", help="API base URL. Required for API-backed retrieval.")
    p.add_argument("--api-key", default="")
    p.add_argument("--model-name", default="gpt-3.5-turbo")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-cases", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=1, help="Parallel workers for case-wise retrieval. 1 means sequential.")
    p.add_argument("--resume", action="store_true", help="Resume from existing output JSONL and skip completed case_ids.")
    p.add_argument("--path-map", action="append", default=[])
    return p.parse_args()


def _render_rule_catalog(active_rules: list[Rule]) -> str:
    lines: list[str] = []
    for rule in sort_rules_by_priority(active_rules):
        rid = get_rule_id(rule)
        title = get_rule_title(rule)
        instruction = get_rule_instruction_text(rule)
        blob = f"- {rid} | {title}"
        if instruction:
            blob += f" | {instruction}"
        lines.append(blob)
    return "\n".join(lines)


def _build_selection_prompt(sample: CaseSample, active_rules: list[Rule], top_k: int) -> str:
    ctx = sample.context
    case_lines = [
        f"case_id: {get_case_key(sample)}",
        f"view_position: {ctx.view_position}",
        f"visible_regions: {', '.join(ctx.visible_regions) if ctx.visible_regions else 'none'}",
        f"quality_flags: {', '.join(ctx.quality_flags) if ctx.quality_flags else 'none'}",
        f"has_prior: {ctx.has_prior}",
    ]
    return (
        "You are selecting reporting rules for a chest X-ray report-generation system.\n"
        f"Given the chest X-ray image and available active rules, select up to {int(max(1, top_k))} rule IDs "
        "that are most relevant for generating a faithful Findings + Impression report.\n"
        "Select only from the provided rule IDs. Do not invent new rule IDs.\n"
        "Do not use or infer from the reference report.\n"
        "Return JSON only:\n"
        '{"selected_rule_ids": ["..."], "reason": "..."}\n\n'
        "If the image appears largely normal, you may select normality or unsupported-finding guardrail rules.\n\n"
        "Case context:\n"
        + "\n".join(case_lines)
        + "\n\nAvailable rules:\n"
        + _render_rule_catalog(active_rules)
    )


def _call_rule_selector(prompt: str, image_path: str, args: argparse.Namespace) -> str:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    data_url = image_path_to_data_url(image_path)
    if data_url:
        content.append({"type": "image_url", "image_url": {"url": data_url}})
    payload = {
        "model": args.model_name,
        "messages": [{"role": "user", "content": content}],
        "temperature": float(args.temperature),
        "max_tokens": int(args.max_tokens),
        "stream": False,
    }
    raw_text, _ = call_chat_completions(
        api_base=args.api_base,
        api_key=args.api_key,
        payload=payload,
        timeout=int(args.timeout),
        retries=int(args.retries),
        backoff_seconds=1.5,
        caller="Rule Retrieval API",
    )
    return raw_text


def _fallback_rules(active_rules: list[Rule], top_k: int) -> list[Rule]:
    k = int(top_k) if int(top_k) > 0 else len(active_rules)
    return sort_rules_by_priority(active_rules)[:k]


def _process_one(
    *,
    sample: CaseSample,
    active_rules: list[Rule],
    active_rule_ids: set[str],
    fallback_rules: list[Rule],
    top_k: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    case_id = get_case_key(sample)
    prompt = _build_selection_prompt(sample, active_rules, int(top_k))
    raw_response = ""
    fallback_used = False
    selected_rules: list[Rule] = []
    reason = ""
    try:
        raw_response = _call_rule_selector(prompt, sample.image_path or sample.context.image_path, args)
    except Exception as exc:
        raw_response = f"[RULE-RETRIEVAL-ERROR] {exc}"

    try:
        parsed = parse_json_object(raw_response)
        ids = parsed.get("selected_rule_ids", [])
        if not isinstance(ids, list):
            ids = []
        clean_ids = []
        seen = set()
        for rid in ids:
            rid_str = str(rid).strip()
            if not rid_str or rid_str in seen:
                continue
            if rid_str in active_rule_ids:
                seen.add(rid_str)
                clean_ids.append(rid_str)
        reason = str(parsed.get("reason", "") or "").strip()
        if clean_ids:
            by_id = {get_rule_id(r): r for r in active_rules}
            selected_rules = [by_id[rid] for rid in clean_ids if rid in by_id][: int(top_k)]
        else:
            fallback_used = True
            selected_rules = list(fallback_rules)
            if not reason:
                reason = "Fallback to priority-ranked active rules because no legal rule_id was selected."
    except Exception:
        fallback_used = True
        selected_rules = list(fallback_rules)
        reason = "Fallback to priority-ranked active rules because response JSON parsing failed."

    selected_rule_ids = [get_rule_id(r) for r in selected_rules]
    return {
        "case_id": case_id,
        "selected_rule_ids": selected_rule_ids,
        "selected_rules": [{"rule_id": get_rule_id(r), "title": get_rule_title(r)} for r in selected_rules],
        "reason": reason,
        "raw_response": raw_response,
        "fallback_used": bool(fallback_used),
    }


def main() -> None:
    args = parse_args()
    rows = read_jsonl(Path(expand_cli_path(args.cases)))
    mappings = parse_path_mappings(getattr(args, "path_map", []))
    if mappings:
        rows = [remap_case_row_paths(r, mappings) for r in rows]
    if args.max_cases and int(args.max_cases) > 0:
        rows = rows[: int(args.max_cases)]
    if not rows:
        raise ValueError(f"No cases found: {args.cases}")

    codex = ClinicalCodexStore(Path(expand_cli_path(args.codex))).load()
    active_rules = [r for r in list(codex.rules or []) if get_rule_status(r) == "active"]
    if not active_rules:
        raise ValueError("No active rules found in codex.")

    out_path = Path(expand_cli_path(args.output))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows: list[dict[str, Any]] = []
    done_case_ids: set[str] = set()
    if bool(args.resume) and out_path.exists():
        existing_rows = read_jsonl(out_path)
        done_case_ids = {str(row.get("case_id", "")).strip() for row in existing_rows if isinstance(row, dict) and str(row.get("case_id", "")).strip()}

    outputs: list[dict[str, Any]] = list(existing_rows)
    active_rule_ids = {get_rule_id(r) for r in active_rules}
    fallback_rules = _fallback_rules(active_rules, int(args.top_k))

    pending: list[tuple[int, CaseSample]] = []
    for idx, row in enumerate(rows):
        sample = CaseSample.from_dict(row)
        case_id = get_case_key(sample)
        if case_id and case_id in done_case_ids:
            continue
        pending.append((idx, sample))

    workers = max(1, int(args.num_workers))
    new_rows: list[tuple[int, dict[str, Any]]] = []
    if workers <= 1:
        for processed_count, (idx, sample) in enumerate(pending, start=1):
            result = _process_one(
                sample=sample,
                active_rules=active_rules,
                active_rule_ids=active_rule_ids,
                fallback_rules=fallback_rules,
                top_k=int(args.top_k),
                args=args,
            )
            case_id = str(result.get("case_id", "")).strip()
            if case_id:
                done_case_ids.add(case_id)
            new_rows.append((idx, result))
            if processed_count % 20 == 0 or processed_count == len(pending):
                print(f"[rule-retrieval] processed={processed_count}/{len(pending)}")
    else:
        print(f"[rule-retrieval][parallel] num_workers={workers} pending_cases={len(pending)}")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {
                ex.submit(
                    _process_one,
                    sample=sample,
                    active_rules=active_rules,
                    active_rule_ids=active_rule_ids,
                    fallback_rules=fallback_rules,
                    top_k=int(args.top_k),
                    args=args,
                ): idx
                for idx, sample in pending
            }
            processed_count = 0
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                try:
                    result = fut.result()
                except Exception as exc:
                    raise RuntimeError(f"Rule retrieval failed: case_index={idx} err={exc}") from exc
                case_id = str(result.get("case_id", "")).strip()
                if case_id:
                    done_case_ids.add(case_id)
                new_rows.append((idx, result))
                processed_count += 1
                if processed_count % 20 == 0 or processed_count == len(pending):
                    print(f"[rule-retrieval] processed={processed_count}/{len(pending)}")

    new_rows.sort(key=lambda x: x[0])
    outputs.extend([row for _, row in new_rows])

    deduped: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    for row in outputs:
        if not isinstance(row, dict):
            continue
        case_id = str(row.get("case_id", "")).strip()
        if case_id and case_id in seen_case_ids:
            continue
        if case_id:
            seen_case_ids.add(case_id)
        deduped.append(row)

    write_jsonl(out_path, deduped)
    print(f"[rule-retrieval][saved] {out_path}")


if __name__ == "__main__":
    main()





