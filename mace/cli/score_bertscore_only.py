from __future__ import annotations

import argparse
from pathlib import Path

from mace.cli.run_generator_only import (
    _build_score_pairs,
    _compute_bertscore,
    _load_existing_records_for_resume,
)
from mace.schema import CaseSample
from mace.utils import expand_cli_path, parse_path_mappings, read_jsonl, remap_case_row_paths, write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, description="Compute BERTScore only using MACE's native implementation.")
    p.add_argument("--cases", required=True, help="Path to cases jsonl.")
    p.add_argument("--preds", required=True, help="Path to existing generator outputs (.jsonl or output dir).")
    p.add_argument("--output", required=True, help="Path to save BS-only score json.")
    p.add_argument("--bertscore-model", required=True, help="BERTScore model name/path.")
    p.add_argument(
        "--path-map",
        action="append",
        default=[],
        help="Optional path remap like /data/project=/workspace/project",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    case_rows = read_jsonl(Path(expand_cli_path(args.cases)))
    path_mappings = parse_path_mappings(list(args.path_map or []))
    if path_mappings:
        case_rows = [remap_case_row_paths(r, path_mappings) for r in case_rows]
    if not case_rows:
        raise ValueError(f"No cases found: {args.cases}")

    preds_path = Path(expand_cli_path(args.preds))
    records = _load_existing_records_for_resume(preds_path)
    if not records:
        raise ValueError(f"No prediction records found: {preds_path}")

    samples = [CaseSample.from_dict(r) for r in case_rows]
    refs, hyps = _build_score_pairs(samples, records)
    if not refs or not hyps:
        raise ValueError("No aligned (reference, prediction) pairs found for BERTScore.")

    metrics = _compute_bertscore(refs, hyps, str(args.bertscore_model or ""))
    payload = {
        "backend": "mace_native_bertscore_only",
        "success": True,
        "num_samples": len(refs),
        "metrics": metrics,
        "preds": str(preds_path),
        "cases": str(args.cases),
        "bertscore_model": str(args.bertscore_model),
    }
    out = Path(expand_cli_path(args.output))
    write_json(out, payload)
    print(f"[score-bertscore-only] n={len(refs)} BS={float(metrics.get('BS', 0.0)):.4f}")
    print(f"[score-bertscore-only][saved] {out}")


if __name__ == "__main__":
    main()


