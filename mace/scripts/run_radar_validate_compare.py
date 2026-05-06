from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mace.cli.run_generator_only import (
    _build_score_pairs,
    _compute_scores,
    _compute_text_metrics,
    _load_existing_records_for_resume,
    _print_score_summary,
)
from mace.schema import CaseSample
from mace.utils import expand_cli_path, read_jsonl, write_json, write_jsonl


DEFAULT_MACE_CASES = "mace/data/cases_demo.jsonl"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, 
        description="End-to-end pipeline: MACE cases -> Radar inference -> MACE scoring -> optional baseline comparison."
    )
    p.add_argument("--mace-cases", "--ace-cases", dest="mace_cases", default=DEFAULT_MACE_CASES, help="MACE cases jsonl.")
    p.add_argument("--radar-root", required=True, help="Path to Radar project root.")
    p.add_argument("--image-root", required=True, help="MIMIC-CXR image root used by Radar image_folder.")
    p.add_argument("--output-dir", required=True, help="Pipeline output folder.")
    p.add_argument(
        "--radar-base-model",
        required=True,
        help="Radar base model name/path for --model_name_or_path, e.g. Salesforce/xgen-mm-phi3-mini-instruct-interleave-r-v1.5",
    )
    p.add_argument(
        "--radar-checkpoint-dir",
        required=True,
        help="Local Radar checkpoint directory containing pytorch_model.bin for --sft_model_name_or_path.",
    )
    p.add_argument(
        "--radar-stage",
        type=int,
        default=0,
        help="Radar stage flag. Use 0 for the simplest generation-only baseline.",
    )
    p.add_argument(
        "--radar-topk",
        type=int,
        default=0,
        help="Radar top-k supplementary knowledge count. Stage 0 ignores this.",
    )
    p.add_argument(
        "--radar-clinical-context-json",
        default="",
        help="Optional prebuilt Radar clinical_context.json. If empty, create a blank file from MACE cases.",
    )
    p.add_argument("--radar-knowledge-path", default="", help="Required when --radar-stage > 0.")
    p.add_argument("--radar-image-annotation-path", default="", help="Required when --radar-stage > 0.")
    p.add_argument("--radar-sentence-knowledge-path", default="", help="Required when --radar-stage > 0.")
    p.add_argument("--radar-gt-observation-path", default="", help="Required when --radar-stage > 0.")
    p.add_argument(
        "--python-exe",
        default=sys.executable,
        help="Python executable used to launch Radar inference.",
    )
    p.add_argument(
        "--launcher",
        choices=["python", "deepspeed"],
        default="python",
        help="Launcher used for Radar inference.",
    )
    p.add_argument(
        "--deepspeed-exe",
        default="deepspeed",
        help="Deepspeed executable when --launcher=deepspeed.",
    )
    p.add_argument(
        "--deepspeed-config",
        default="",
        help="Optional DeepSpeed config json passed as --deepspeed.",
    )
    p.add_argument(
        "--deepspeed-include",
        default="",
        help="Optional deepspeed --include value, e.g. localhost:0,1.",
    )
    p.add_argument(
        "--per-device-eval-batch-size",
        type=int,
        default=1,
        help="Radar eval batch size. Keep small unless you know your GPU headroom.",
    )
    p.add_argument(
        "--dataloader-num-workers",
        type=int,
        default=0,
        help="Radar dataloader workers. 0 is safer on Windows.",
    )
    p.add_argument("--bf16", action="store_true", help="Pass --bf16 True to Radar inference.")
    p.add_argument(
        "--skip-radar-run",
        action="store_true",
        help="Skip Radar inference and reuse an existing valid_results.json under output-dir/radar_outputs.",
    )
    p.add_argument(
        "--mace-preds",
        "--ace-preds",
        dest="mace_preds",
        default="",
        help="Optional MACE prediction outputs (.jsonl or output dir) to score and compare against Radar.",
    )
    p.add_argument("--score-enable-green", action="store_true", help="Enable GREEN in MACE scoring.")
    p.add_argument(
        "--score-green-shards",
        type=int,
        default=4,
        help="GREEN sharding for MACE scoring.",
    )
    p.add_argument(
        "--score-radgraph-shards",
        type=int,
        default=4,
        help="RadGraph sharding for MACE scoring.",
    )
    p.add_argument("--score-meteor", action="store_true", help="Also compute METEOR.")
    p.add_argument("--score-bertscore", action="store_true", help="Also compute BERTScore.")
    p.add_argument("--bertscore-model", default="", help="BERTScore model path/name.")
    p.add_argument("--score-radgraph-cmd", default="", help="Optional external RadGraph metric command.")
    p.add_argument("--score-green-cmd", default="", help="Optional external GREEN metric command.")
    return p.parse_args()


def _normalize_text(text: Any) -> str:
    return " ".join(str(text or "").replace("\n", " ").split())


def _ensure_file(path: Path, label: str) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def _ensure_dir(path: Path, label: str) -> None:
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"{label} not found: {path}")


def _load_case_rows(cases_path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(cases_path)
    if not rows:
        raise ValueError(f"No cases found in {cases_path}")
    return rows


def _resolve_relative_image_path(row: dict[str, Any], image_root: Path) -> str:
    ctx = row.get("context", {}) if isinstance(row.get("context", {}), dict) else {}
    extra = ctx.get("extra", {}) if isinstance(ctx.get("extra", {}), dict) else {}
    rel = str(extra.get("relative_image_path", "")).strip()
    if rel:
        return rel.replace("\\", "/")

    image_path = str(row.get("image_path", "") or ctx.get("image_path", "")).strip()
    if not image_path:
        raise ValueError(f"Missing image_path for case_id={row.get('case_id', '')}")

    img = Path(image_path)
    try:
        rel_path = img.resolve().relative_to(image_root.resolve())
    except Exception:
        rel_path = None
    if rel_path is None:
        raise ValueError(
            f"Cannot derive image path relative to image_root for case_id={row.get('case_id', '')}: {image_path}"
        )
    return rel_path.as_posix()


def _extract_study_id(relative_image_path: str) -> str:
    parts = [x for x in relative_image_path.replace("\\", "/").split("/") if x]
    if len(parts) < 3:
        raise ValueError(f"Unexpected MIMIC relative image path: {relative_image_path}")
    return parts[2]


def _build_annotation_and_context(
    case_rows: list[dict[str, Any]],
    image_root: Path,
    clinical_context_override: Path | None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    annotation_val: dict[str, Any] = {}
    clinical_context = {}
    manifest_rows: list[dict[str, Any]] = []

    if clinical_context_override is not None:
        _ensure_file(clinical_context_override, "Radar clinical_context.json")
        clinical_context = json.loads(clinical_context_override.read_text(encoding="utf-8"))
        if not isinstance(clinical_context, dict):
            raise ValueError(f"clinical_context json must be an object: {clinical_context_override}")

    for row in case_rows:
        case_id = str(row.get("case_id", "")).strip()
        if not case_id:
            raise ValueError("Encountered empty case_id in ACE cases.")
        rel_path = _resolve_relative_image_path(row, image_root)
        study_id = _extract_study_id(rel_path)
        ref_report = _normalize_text(row.get("ref_report", ""))
        annotation_val[case_id] = {
            "image_path": rel_path,
            "prior_image_path": rel_path,
            "findings": ref_report,
        }
        clinical_context.setdefault(study_id, {})
        manifest_rows.append(
            {
                "case_id": case_id,
                "study_id": study_id,
                "relative_image_path": rel_path,
                "ref_report": ref_report,
            }
        )

    annotation = {
        # Mirror validate cases into all splits so Radar inference does not trip on empty split handling.
        "train": dict(annotation_val),
        "val": dict(annotation_val),
        "test": dict(annotation_val),
    }
    return annotation, clinical_context, manifest_rows


def _prepare_radar_inputs(args: argparse.Namespace, case_rows: list[dict[str, Any]], image_root: Path, output_dir: Path) -> dict[str, Path]:
    work_dir = output_dir / "radar_inputs"
    work_dir.mkdir(parents=True, exist_ok=True)

    clinical_context_override = None
    if str(args.radar_clinical_context_json or "").strip():
        clinical_context_override = Path(expand_cli_path(args.radar_clinical_context_json))

    annotation, clinical_context, manifest_rows = _build_annotation_and_context(
        case_rows=case_rows,
        image_root=image_root,
        clinical_context_override=clinical_context_override,
    )

    annotation_path = work_dir / "annotation.json"
    clinical_context_path = work_dir / "clinical_context.json"
    manifest_path = work_dir / "case_manifest.jsonl"

    write_json(annotation_path, annotation)
    write_json(clinical_context_path, clinical_context)
    write_jsonl(manifest_path, manifest_rows)

    return {
        "work_dir": work_dir,
        "annotation_path": annotation_path,
        "clinical_context_path": clinical_context_path,
        "manifest_path": manifest_path,
    }


def _build_radar_command(args: argparse.Namespace, radar_root: Path, radar_inputs: dict[str, Path], radar_output_dir: Path) -> list[str]:
    if args.launcher == "deepspeed":
        cmd = [str(args.deepspeed_exe)]
        include = str(args.deepspeed_include or "").strip()
        if include:
            cmd.extend(["--include", include])
        cmd.extend(["src/inference.py"])
    else:
        cmd = [str(args.python_exe), "src/inference.py"]

    ds_cfg = str(args.deepspeed_config or "").strip()
    if ds_cfg:
        cmd.extend(["--deepspeed", ds_cfg])

    cmd.extend(
        [
            "--stage",
            str(int(args.radar_stage)),
            "--topk",
            str(int(args.radar_topk)),
            "--model_name_or_path",
            str(args.radar_base_model),
            "--sft_model_name_or_path",
            str(args.radar_checkpoint_dir),
            "--data_path",
            str(radar_inputs["annotation_path"]),
            "--clinical_context_path",
            str(radar_inputs["clinical_context_path"]),
            "--image_folder",
            str(args.image_root),
            "--output_dir",
            str(radar_output_dir),
            "--per_device_train_batch_size",
            "1",
            "--gradient_accumulation_steps",
            "1",
            "--per_device_eval_batch_size",
            str(int(args.per_device_eval_batch_size)),
            "--num_train_epochs",
            "1",
            "--eval_strategy",
            "no",
            "--save_strategy",
            "no",
            "--save_total_limit",
            "1",
            "--learning_rate",
            "1e-4",
            "--weight_decay",
            "0.0",
            "--warmup_ratio",
            "0.0",
            "--lr_scheduler_type",
            "cosine",
            "--logging_steps",
            "10",
            "--log_level",
            "info",
            "--model_max_length",
            "2048",
            "--num_beams",
            "1",
            "--save_safetensors",
            "False",
            "--dataloader_num_workers",
            str(int(args.dataloader_num_workers)),
            "--predict_with_generate",
            "True",
            "--prediction_loss_only",
            "False",
            "--lazy_preprocess",
            "True",
            "--remove_unused_columns",
            "False",
            "--ddp_find_unused_parameters",
            "False",
            "--debug_model",
            "False",
            "--metric_for_best_model",
            "eval_BLEU_4",
            "--report_to",
            "none",
        ]
    )

    if args.bf16:
        cmd.extend(["--bf16", "True"])

    if int(args.radar_stage) > 0:
        required = {
            "radar_knowledge_path": args.radar_knowledge_path,
            "radar_image_annotation_path": args.radar_image_annotation_path,
            "radar_sentence_knowledge_path": args.radar_sentence_knowledge_path,
            "radar_gt_observation_path": args.radar_gt_observation_path,
        }
        for label, raw in required.items():
            if not str(raw or "").strip():
                raise ValueError(f"--{label.replace('_', '-')} is required when --radar-stage > 0")
        cmd.extend(
            [
                "--knowledge_path",
                str(args.radar_knowledge_path),
                "--image_annotation_path",
                str(args.radar_image_annotation_path),
                "--sentence_knowledge_path",
                str(args.radar_sentence_knowledge_path),
                "--gt_observation_path",
                str(args.radar_gt_observation_path),
            ]
        )
    return cmd


def _run_command(cmd: list[str], cwd: Path) -> None:
    print("[radar-compare][run] cwd=" + str(cwd))
    print("[radar-compare][run] cmd=" + subprocess.list2cmdline(cmd))
    proc = subprocess.run(cmd, cwd=str(cwd))
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}")


def _convert_radar_valid_results(
    case_rows: list[dict[str, Any]],
    radar_valid_results_path: Path,
    out_jsonl: Path,
) -> list[dict[str, Any]]:
    _ensure_file(radar_valid_results_path, "Radar valid_results.json")
    data = json.loads(radar_valid_results_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Radar valid_results.json must be an object: {radar_valid_results_path}")

    rows_out: list[dict[str, Any]] = []
    missing: list[str] = []
    for idx, row in enumerate(case_rows):
        case_id = str(row.get("case_id", "")).strip()
        pred = data.get(case_id)
        if not isinstance(pred, dict):
            missing.append(case_id)
            continue
        rows_out.append(
            {
                "case_id": case_id,
                "case_index": idx,
                "pred_report": _normalize_text(pred.get("hyp", "")),
                "reference_report": _normalize_text(pred.get("ref", row.get("ref_report", ""))),
                "source": "radar_valid_results",
            }
        )

    if missing:
        print(f"[radar-compare][warn] missing {len(missing)} cases in valid_results.json")
    if not rows_out:
        raise ValueError("No Radar predictions were aligned back to ACE cases.")
    write_jsonl(out_jsonl, rows_out)
    return rows_out


def _score_records(
    *,
    case_rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    score_dir: Path,
    score_output_path: Path,
    enable_green: bool,
    green_shards: int,
    radgraph_shards: int,
    score_meteor: bool,
    score_bertscore: bool,
    bertscore_model: str,
    score_radgraph_cmd: str,
    score_green_cmd: str,
    label: str,
) -> dict[str, Any]:
    samples = [CaseSample.from_dict(r) for r in case_rows]
    refs, hyps = _build_score_pairs(samples, records)
    if not refs or not hyps:
        raise ValueError(f"No aligned score pairs for {label}.")

    score = _compute_scores(
        refs,
        hyps,
        score_dir=score_dir,
        enable_radgraph=True,
        enable_green=enable_green,
        run_combined=True,
        green_shards=green_shards,
        radgraph_shards=radgraph_shards,
    )
    text_metrics, text_warnings = _compute_text_metrics(
        refs=refs,
        hyps=hyps,
        score_meteor=score_meteor,
        score_bertscore=score_bertscore,
        bertscore_model=bertscore_model,
        score_radgraph_cmd=score_radgraph_cmd,
        score_green_cmd=score_green_cmd,
    )
    score["metrics"] = {**dict(score.get("metrics", {}) or {}), **text_metrics}
    if text_warnings:
        score["warnings"] = list(score.get("warnings", []) or []) + text_warnings
    score["label"] = label
    score["num_samples_aligned"] = len(refs)
    write_json(score_output_path, score)
    _print_score_summary(score, score_output_path)
    return score


def _safe_metric(score: dict[str, Any], key: str) -> float | None:
    try:
        val = (score.get("metrics") or {}).get(key)
        if val is None:
            return None
        return float(val)
    except Exception:
        return None


def _write_comparison(
    radar_score: dict[str, Any],
    radar_score_path: Path,
    compare_out_dir: Path,
    ace_score: dict[str, Any] | None = None,
    ace_score_path: Path | None = None,
) -> None:
    compare_out_dir.mkdir(parents=True, exist_ok=True)
    metric_keys = [
        "f1chexbert_5_micro_f1",
        "f1chexbert_all_micro_f1",
        "radgraph_simple",
        "radgraph_partial",
        "radgraph_complete",
        "green",
        "B-1",
        "B-4",
        "R-L",
        "MTR",
        "BS",
        "RadGraph_F1",
        "GREEN",
    ]

    rows = []
    for key in metric_keys:
        radar_val = _safe_metric(radar_score, key)
        ace_val = _safe_metric(ace_score, key) if ace_score is not None else None
        row = {"metric": key, "radar": radar_val, "ace": ace_val}
        if radar_val is not None and ace_val is not None:
            row["delta_radar_minus_ace"] = radar_val - ace_val
        rows.append(row)

    summary = {
        "radar_score_path": str(radar_score_path),
        "ace_score_path": str(ace_score_path) if ace_score_path is not None else "",
        "rows": rows,
    }
    write_json(compare_out_dir / "score_comparison.json", summary)

    lines = ["# Radar vs ACE", "", f"- Radar score: `{radar_score_path}`"]
    if ace_score_path is not None:
        lines.append(f"- ACE score: `{ace_score_path}`")
    lines.extend(["", "| metric | radar | ace | delta_radar_minus_ace |", "|---|---:|---:|---:|"])
    for row in rows:
        radar_txt = "" if row["radar"] is None else f"{row['radar']:.6f}"
        ace_txt = "" if row["ace"] is None else f"{row['ace']:.6f}"
        delta_val = row.get("delta_radar_minus_ace")
        delta_txt = "" if delta_val is None else f"{delta_val:.6f}"
        lines.append(f"| {row['metric']} | {radar_txt} | {ace_txt} | {delta_txt} |")
    (compare_out_dir / "score_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()

    cases_path = Path(expand_cli_path(args.mace_cases))
    radar_root = Path(expand_cli_path(args.radar_root))
    image_root = Path(expand_cli_path(args.image_root))
    output_dir = Path(expand_cli_path(args.output_dir))
    radar_ckpt_dir = Path(expand_cli_path(args.radar_checkpoint_dir))

    _ensure_file(cases_path, "ACE cases jsonl")
    _ensure_dir(radar_root, "Radar root")
    _ensure_dir(image_root, "MIMIC image root")
    _ensure_dir(radar_ckpt_dir, "Radar checkpoint dir")
    _ensure_file(radar_ckpt_dir / "pytorch_model.bin", "Radar checkpoint pytorch_model.bin")

    output_dir.mkdir(parents=True, exist_ok=True)
    case_rows = _load_case_rows(cases_path)
    radar_inputs = _prepare_radar_inputs(args=args, case_rows=case_rows, image_root=image_root, output_dir=output_dir)

    radar_output_dir = output_dir / "radar_outputs"
    radar_output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_radar_run:
        cmd = _build_radar_command(args=args, radar_root=radar_root, radar_inputs=radar_inputs, radar_output_dir=radar_output_dir)
        _run_command(cmd, cwd=radar_root)

    radar_valid_results_path = radar_output_dir / "valid_results.json"
    radar_preds_jsonl = output_dir / "radar_valid_preds_for_ace.jsonl"
    radar_records = _convert_radar_valid_results(
        case_rows=case_rows,
        radar_valid_results_path=radar_valid_results_path,
        out_jsonl=radar_preds_jsonl,
    )

    radar_score_path = output_dir / "radar_valid_score.json"
    radar_score = _score_records(
        case_rows=case_rows,
        records=radar_records,
        score_dir=output_dir / "radar_score_artifacts",
        score_output_path=radar_score_path,
        enable_green=bool(args.score_enable_green),
        green_shards=int(args.score_green_shards),
        radgraph_shards=int(args.score_radgraph_shards),
        score_meteor=bool(args.score_meteor),
        score_bertscore=bool(args.score_bertscore),
        bertscore_model=str(args.bertscore_model or ""),
        score_radgraph_cmd=str(args.score_radgraph_cmd or ""),
        score_green_cmd=str(args.score_green_cmd or ""),
        label="radar_valid",
    )

    ace_score = None
    ace_score_path = None
    ace_preds_raw = str(args.mace_preds or "").strip()
    if ace_preds_raw:
        ace_preds_path = Path(expand_cli_path(ace_preds_raw))
        ace_records = _load_existing_records_for_resume(ace_preds_path)
        if not ace_records:
            raise ValueError(f"No ACE prediction records found: {ace_preds_path}")
        ace_score_path = output_dir / "ace_score.json"
        ace_score = _score_records(
            case_rows=case_rows,
            records=ace_records,
            score_dir=output_dir / "ace_score_artifacts",
            score_output_path=ace_score_path,
            enable_green=bool(args.score_enable_green),
            green_shards=int(args.score_green_shards),
            radgraph_shards=int(args.score_radgraph_shards),
            score_meteor=bool(args.score_meteor),
            score_bertscore=bool(args.score_bertscore),
            bertscore_model=str(args.bertscore_model or ""),
            score_radgraph_cmd=str(args.score_radgraph_cmd or ""),
            score_green_cmd=str(args.score_green_cmd or ""),
            label="ace_reference",
        )

    _write_comparison(
        radar_score=radar_score,
        radar_score_path=radar_score_path,
        compare_out_dir=output_dir,
        ace_score=ace_score,
        ace_score_path=ace_score_path,
    )
    print(f"[radar-compare][done] outputs={output_dir}")


if __name__ == "__main__":
    main()


