from __future__ import annotations

import argparse
from pathlib import Path

from mace.cli.run_generator_only import _build_score_pairs, _load_existing_records_for_resume
from mace.radeval_metrics import compute_radeval_scores
from mace.schema import CaseSample
from mace.utils import expand_cli_path, parse_path_mappings, read_jsonl, remap_case_row_paths, write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, description="Compute GREEN only using existing MACE prediction outputs.")
    p.add_argument("--cases", required=True, help="Path to cases jsonl.")
    p.add_argument("--preds", required=True, help="Path to existing generator outputs (.jsonl or output dir).")
    p.add_argument("--output", required=True, help="Path to save GREEN-only score json.")
    p.add_argument("--green-shards", type=int, default=8, help="Number of GREEN shards for parallel scoring.")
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
        raise ValueError("No aligned (reference, prediction) pairs found for GREEN scoring.")

    out = Path(expand_cli_path(args.output))
    score = compute_radeval_scores(
        refs,
        hyps,
        output_dir=out.parent / "radeval_outputs_green_only",
        enable_chexbert=False,
        enable_radgraph=False,
        enable_green=True,
        run_combined=False,
        green_shards=int(max(1, int(args.green_shards))),
        radgraph_shards=1,
    )
    score["backend"] = "mace_green_only"
    score["preds"] = str(preds_path)
    score["cases"] = str(args.cases)
    write_json(out, score)

    green = None
    try:
        green = float((score.get("metrics") or {}).get("green"))
    except Exception:
        green = None
    if green is None:
        print(f"[score-green-only] n={len(refs)} GREEN=NA")
    else:
        print(f"[score-green-only] n={len(refs)} GREEN={green:.4f}")
    print(f"[score-green-only][saved] {out}")


if __name__ == "__main__":
    main()


