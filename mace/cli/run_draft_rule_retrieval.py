from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from mace.retrieval_utils import (
    build_ranked_rule_payloads,
    build_rule_score_map,
    is_guardrail_rule,
    load_active_rules,
    load_draft_reports,
    rule_to_text,
    sort_rule_dicts_by_priority,
)
from mace.rule_selection import get_case_key, get_rule_id, get_rule_title
from mace.utils import expand_cli_path, read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, description="Draft-report-conditioned cosine rule retrieval.")
    p.add_argument("--cases", required=True, help="Path to cases JSONL.")
    p.add_argument("--draft-outputs", required=True, help="Path to no-rule baseline draft outputs JSONL.")
    p.add_argument("--codex", "--playbook", dest="codex", required=True, help="Path to final codex JSON.")
    p.add_argument("--output", required=True, help="Path to retrieved rules JSONL.")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--rule-text-fields", default="title,subtype,scope,instruction")
    p.add_argument("--case-id-field", default="case_id")
    p.add_argument("--draft-text-field", default="pred_report")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-cases", type=int, default=0)
    p.add_argument("--method", choices=["draft_text_cosine", "guardrail_plus_draft_text_cosine"], default="draft_text_cosine")
    p.add_argument("--always-on-guardrails", action="store_true")
    p.add_argument("--max-guardrails", type=int, default=4)
    p.add_argument("--save-all-scores", action="store_true")
    return p.parse_args()


def _parse_rule_text_fields(raw: str) -> List[str]:
    return [part.strip().lower() for part in str(raw or "").split(",") if part.strip()]


def _load_encoder(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required for draft rule retrieval. "
            "Install it with: pip install sentence-transformers"
        ) from exc
    return SentenceTransformer(model_name)


def _encode_texts(model: Any, texts: List[str], batch_size: int) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    embs = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=max(1, int(batch_size)),
        show_progress_bar=len(texts) >= max(64, batch_size),
    )
    return np.asarray(embs, dtype=np.float32)


def _topk_indices(scores: np.ndarray, k: int) -> List[int]:
    if scores.ndim != 1:
        raise ValueError("scores must be 1D")
    if scores.size == 0 or k <= 0:
        return []
    k = min(int(k), int(scores.size))
    order = np.argsort(-scores)[:k]
    return [int(x) for x in order.tolist()]


def _dedupe_rule_ids_in_order(payloads: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: set[str] = set()
    out: List[Dict[str, Any]] = []
    for item in payloads:
        rid = str(item.get("rule_id", "") or "").strip()
        if not rid or rid in seen:
            continue
        seen.add(rid)
        out.append(item)
    return out


def _select_with_guardrails(
    *,
    rules: List[Dict[str, Any]],
    scores: np.ndarray,
    top_k: int,
    max_guardrails: int,
) -> tuple[List[Dict[str, Any]], int, int]:
    guardrail_rules = sort_rule_dicts_by_priority([r for r in rules if is_guardrail_rule(r)])
    guardrail_ids = {get_rule_id(r) for r in guardrail_rules}
    selected_guardrails = guardrail_rules[: max(0, int(max_guardrails))]
    selected_payloads = [
        {
            "rule_id": get_rule_id(rule),
            "score": float(scores[idx]) if idx >= 0 else 0.0,
            "rank": 0,
            "title": get_rule_title(rule),
        }
        for rule, idx in (
            (rule, next((i for i, r in enumerate(rules) if get_rule_id(r) == get_rule_id(rule)), -1))
            for rule in selected_guardrails
        )
    ]
    remaining_k = max(0, int(top_k) - len(selected_payloads))
    obs_indices = [i for i, rule in enumerate(rules) if get_rule_id(rule) not in guardrail_ids]
    obs_scores = scores[obs_indices] if obs_indices else np.zeros((0,), dtype=np.float32)
    top_obs_local = _topk_indices(obs_scores, remaining_k)
    for local_idx in top_obs_local:
        global_idx = obs_indices[local_idx]
        selected_payloads.append(
            {
                "rule_id": get_rule_id(rules[global_idx]),
                "score": float(scores[global_idx]),
                "rank": 0,
                "title": get_rule_title(rules[global_idx]),
            }
        )
    selected_payloads = _dedupe_rule_ids_in_order(selected_payloads)[: int(top_k)]
    for rank, item in enumerate(selected_payloads, start=1):
        item["rank"] = rank
    return selected_payloads, len(selected_guardrails), max(0, len(selected_payloads) - len(selected_guardrails))


def main() -> None:
    args = parse_args()
    cases = read_jsonl(Path(expand_cli_path(args.cases)))
    if args.max_cases and int(args.max_cases) > 0:
        cases = cases[: int(args.max_cases)]
    if not cases:
        raise ValueError(f"No cases found: {args.cases}")

    active_rules = load_active_rules(expand_cli_path(args.codex))
    if not active_rules:
        raise ValueError(f"No active rules found in codex: {args.codex}")

    top_k = min(max(0, int(args.top_k)), len(active_rules))
    if top_k <= 0:
        raise ValueError("--top-k must be > 0 and there must be active rules.")

    rule_text_fields = _parse_rule_text_fields(args.rule_text_fields)
    rule_texts = [rule_to_text(rule, rule_text_fields) for rule in active_rules]
    draft_map = load_draft_reports(
        expand_cli_path(args.draft_outputs),
        case_id_field=str(args.case_id_field or "case_id"),
        draft_text_field=str(args.draft_text_field or ""),
    )

    encoder = _load_encoder(str(args.embedding_model or "").strip())
    rule_embs = _encode_texts(encoder, rule_texts, int(args.batch_size))
    if rule_embs.shape[0] != len(active_rules):
        raise RuntimeError("Rule embedding count does not match active rule count.")

    rows_out: List[Dict[str, Any]] = []
    for idx, case_row in enumerate(cases, start=1):
        case_id = str(case_row.get(str(args.case_id_field or "case_id"), "") or "").strip()
        if not case_id:
            case_id = get_case_key(case_row)
        draft_report = draft_map.get(case_id, "")
        selected_payloads: List[Dict[str, Any]] = []
        all_scores: Dict[str, float] | None = None
        retrieval_method = str(args.method or "draft_text_cosine")
        num_guardrails = 0
        num_embedding_selected = 0

        scores = np.zeros((len(active_rules),), dtype=np.float32)
        if draft_report.strip():
            draft_emb = _encode_texts(encoder, [draft_report], int(args.batch_size))
            scores = np.matmul(draft_emb[0], rule_embs.T)

        if bool(args.always_on_guardrails) or retrieval_method == "guardrail_plus_draft_text_cosine":
            retrieval_method = "guardrail_plus_draft_text_cosine"
            selected_payloads, num_guardrails, num_embedding_selected = _select_with_guardrails(
                rules=active_rules,
                scores=scores,
                top_k=top_k,
                max_guardrails=int(args.max_guardrails),
            )
        elif draft_report.strip():
            retrieval_method = "draft_text_cosine"
            top_indices = _topk_indices(scores, top_k)
            selected_payloads = build_ranked_rule_payloads(active_rules, scores.tolist(), top_indices)
            num_embedding_selected = len(selected_payloads)

        if bool(args.save_all_scores):
            all_scores = build_rule_score_map(active_rules, scores.tolist())

        selected_rule_ids = [str(item.get("rule_id", "") or "").strip() for item in selected_payloads if str(item.get("rule_id", "") or "").strip()]
        row: Dict[str, Any] = {
            "case_id": case_id,
            "selected_rule_ids": selected_rule_ids,
            "retrieved_rule_ids": list(selected_rule_ids),
            "rule_ids": list(selected_rule_ids),
            "selected_rules": selected_payloads,
            "retrieval_method": retrieval_method,
            "embedding_model": str(args.embedding_model or ""),
            "top_k": int(top_k),
            "num_active_rules": len(active_rules),
            "num_selected_rules": len(selected_rule_ids),
            "draft_report": draft_report,
            "draft_report_chars": len(draft_report),
        }
        if retrieval_method == "guardrail_plus_draft_text_cosine":
            row["num_guardrails"] = int(num_guardrails)
            row["num_embedding_selected"] = int(num_embedding_selected)
        if all_scores is not None:
            row["all_scores"] = all_scores
        rows_out.append(row)
        if idx % 50 == 0 or idx == len(cases):
            print(f"[draft-rule-retrieval] processed={idx}/{len(cases)}")

    write_jsonl(Path(expand_cli_path(args.output)), rows_out)
    print(f"[draft-rule-retrieval][saved] {expand_cli_path(args.output)}")


if __name__ == "__main__":
    main()



