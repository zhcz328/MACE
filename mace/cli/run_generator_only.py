from __future__ import annotations

import argparse
import colorsys
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from mace.detector_bridge import ensure_detector_output_jsonl
from mace.generator import APIGeneratorConfig, ReportGenerator
from mace.codex_store import ClinicalCodexStore
from mace.proposer import (
    FasterRCNNEvidenceProposer,
    FasterRCNNProposerConfig,
    propose_evidence_regions,
)
from mace.radeval_metrics import compute_radeval_scores
from mace.rule_selection import get_rule_id, load_retrieved_rules, select_rules_for_case
from mace.schema import CaseSample, Rule
from mace.utils import (
    expand_cli_path,
    parse_path_mappings,
    read_json,
    read_jsonl,
    remap_case_row_paths,
    write_json,
    write_jsonl,
)

REGION_NAMES_29 = [
    "right lung",
    "right upper lung zone",
    "right mid lung zone",
    "right lower lung zone",
    "right hilar structures",
    "right apical zone",
    "right costophrenic angle",
    "right hemidiaphragm",
    "left lung",
    "left upper lung zone",
    "left mid lung zone",
    "left lower lung zone",
    "left hilar structures",
    "left apical zone",
    "left costophrenic angle",
    "left hemidiaphragm",
    "trachea",
    "spine",
    "right clavicle",
    "left clavicle",
    "aortic arch",
    "mediastinum",
    "upper mediastinum",
    "svc",
    "cardiac silhouette",
    "cavoatrial junction",
    "right atrium",
    "carina",
    "abdomen",
]


def _fmt_seconds(seconds: float) -> str:
    sec = max(0, int(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, 
        description="Run the MACE Clinical Narrative Synthesizer (CNS) on one sample, optionally conditioned on a Clinical Codex."
    )
    p.add_argument("--cases", required=True, help="Path to cases jsonl.")
    p.add_argument(
        "--output",
        required=True,
        help=(
            "Single-case: output json path. "
            "Run-all: output jsonl path OR output directory for per-case json MIMIC-CXR."
        ),
    )
    p.add_argument("--case-index", type=int, default=0, help="0-based case index in jsonl.")
    p.add_argument("--run-all", action="store_true", help="Run all cases in the input jsonl.")
    p.add_argument(
        "--max-cases",
        type=int,
        default=0,
        help="When --run-all is set, run only first N cases. 0 means all.",
    )
    p.add_argument(
        "--progress-every",
        type=int,
        default=20,
        help="Print progress every N cases for --run-all. 0 disables periodic progress.",
    )
    p.add_argument("--api-base", default="", help="API base URL for --mode api. Required when using API-backed generation.")
    p.add_argument("--api-key", default="")
    p.add_argument("--model-name", default="gpt-3.5-turbo")
    p.add_argument(
        "--prompt",
        default="",
        help="Optional full prompt override. If set, use this prompt verbatim for every case.",
    )
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=1200)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--mode", choices=["api", "heuristic"], default="api")
    p.add_argument(
        "--fail-on-generator-error",
        action="store_true",
        help="Do not silently fallback to heuristic generation when the API-backed generator call fails.",
    )
    p.add_argument(
        "--disable-support-image",
        action="store_true",
        help="When set, only send primary image and do not attach segmentation/support image.",
    )
    p.add_argument("--codex", "--playbook", dest="codex", default="", help="Optional Clinical Codex json path.")
    p.add_argument(
        "--use-codex-rules",
        "--use-playbook-rules",
        action="store_true",
        help="Use active Clinical Codex rules. Default is no codex conditioning.",
    )
    p.add_argument(
        "--include-shadow-rules",
        action="store_true",
        help="When --use-codex-rules is on, include shadow rules as well.",
    )
    p.add_argument("--retrieved-rules-jsonl", default="", help="Path to case-wise retrieved rules JSONL.")
    p.add_argument(
        "--rule-selection",
        choices=["all", "retrieved", "random"],
        default="all",
        help="Rule selection mode when --use-codex-rules is enabled.",
    )
    p.add_argument("--rule-top-k", type=int, default=5, help="Top-k rules for retrieved/random selection or fallback.")
    p.add_argument("--rule-selection-seed", type=int, default=0, help="Base seed for deterministic random rule selection.")
    p.add_argument(
        "--use-anatomy-proposer",
        action="store_true",
        help="Enable detector/proposer path. Effective when set OR when --tool-mode=one_shot.",
    )
    p.add_argument(
        "--tool-mode",
        choices=["off", "one_shot"],
        default="off",
        help="off=baseline pure generator; one_shot=allow at most one detector-based local crop lookup.",
    )
    p.add_argument(
        "--region-organized-prompt",
        action="store_true",
        help="Use region-organized prompt block that merges per-region bbox and per-region rules.",
    )
    p.add_argument(
        "--use-suspicious-region-proposer",
        action="store_true",
        help="Use a model-generated suspicious-region top-k list to filter detector regions before analyzer.",
    )
    p.add_argument(
        "--suspicious-region-top-k",
        type=int,
        default=3,
        help="Top-k suspicious regions proposed by the model when --use-suspicious-region-proposer is enabled.",
    )
    p.add_argument(
        "--suspicious-region-strict",
        action="store_true",
        help="If enabled, keep no detector regions when suspicious-region tags cannot be matched.",
    )
    p.add_argument(
        "--suspicious-region-model",
        default="",
        help="Optional model override for suspicious-region proposer (default: --model-name).",
    )
    p.add_argument(
        "--suspicious-region-max-tokens",
        type=int,
        default=400,
        help="Max tokens for suspicious-region proposer API call.",
    )
    p.add_argument("--detector-checkpoint", default="", help="Reserved for future direct detector inference.")
    p.add_argument(
        "--detector-input",
        default="",
        help="Auto detector input root/file when --detector-output-jsonl is not provided.",
    )
    p.add_argument("--detector-config", default="", help="Optional detector config path.")
    p.add_argument("--detector-output-jsonl", default="", help="Precomputed detector outputs JSONL.")
    p.add_argument(
        "--detector-refresh",
        action="store_true",
        help="Force regenerate detector outputs for current run cases and ignore --detector-output-jsonl.",
    )
    p.add_argument("--detector-batch-size", type=int, default=8, help="Auto detector batch size.")
    p.add_argument(
        "--detector-score-threshold",
        type=float,
        default=0.10,
        help="Auto detector score threshold.",
    )
    p.add_argument("--region-top-k", type=int, default=8)
    p.add_argument("--save-region-crops", action="store_true")
    p.add_argument("--region-analyzer-model", default="")
    p.add_argument("--region-analyzer-mode", choices=["heuristic", "api"], default="heuristic")
    p.add_argument(
        "--region-analyzer-workers",
        type=int,
        default=1,
        help="Parallel API workers per case for region analyzer. 1 means sequential.",
    )
    p.add_argument("--evidence-prompt-style", choices=["compact", "verbose"], default="compact")
    p.add_argument(
        "--inject-evidence-into-prompt",
        action="store_true",
        help="Inject regional evidence lines into generator prompt (disabled by default).",
    )
    p.add_argument(
        "--evidence-prompt-max-lines",
        type=int,
        default=6,
        help="Maximum injected evidence lines when --inject-evidence-into-prompt is enabled.",
    )
    p.add_argument(
        "--disable-evidence-observation-gate",
        action="store_true",
        help="Disable strict evidence observation gate; pass analyzer observations directly when non-empty.",
    )
    p.add_argument(
        "--disable-evidence-posthoc-guard",
        action="store_true",
        help="Disable evidence-based post-hoc deletion in generator (keeps raw generated report text).",
    )
    p.add_argument(
        "--hybrid-fallback-no-region",
        action="store_true",
        help="Hybrid routing: if actionable regional evidence is insufficient, fallback to no-region generator for that case.",
    )
    p.add_argument(
        "--hybrid-min-observation-count",
        type=int,
        default=1,
        help="Hybrid routing threshold: minimum number of non-empty regional observations to keep region chain.",
    )
    p.add_argument(
        "--hybrid-min-observation-confidence",
        type=float,
        default=0.85,
        help="Hybrid routing threshold: minimum confidence for a regional observation to count as actionable.",
    )
    p.add_argument("--score", action="store_true", help="Compute metrics directly after generation.")
    p.add_argument(
        "--score-output",
        default="",
        help="Optional JSON path to save score summary. Default: auto path under output location.",
    )
    p.add_argument("--score-meteor", action="store_true", help="Also compute METEOR (NLTK).")
    p.add_argument("--score-bertscore", action="store_true", help="Also compute BERTScore.")
    p.add_argument("--bertscore-model", default="", help="BERTScore model name/path when --score-bertscore is set.")
    p.add_argument("--score-chexbert", action="store_true", help="Also compute CheXbert F1 metrics.")
    p.add_argument("--chexbert-checkpoint", default="", help="Path to CheXbert checkpoint (.pth).")
    p.add_argument(
        "--score-enable-green",
        action="store_true",
        help="Enable GREEN metric in RadEval (disabled by default to avoid OOM).",
    )
    p.add_argument(
        "--score-green-shards",
        type=int,
        default=1,
        help="Split GREEN scoring into N shards (>=1) to reduce memory pressure.",
    )
    p.add_argument(
        "--score-radgraph-shards",
        type=int,
        default=1,
        help="Split RadGraph scoring into N shards (>=1) to reduce memory pressure.",
    )
    p.add_argument(
        "--score-disable-radgraph",
        action="store_true",
        help="Disable RadGraph metric and keep CheXbert-only scoring.",
    )
    p.add_argument(
        "--score-skip-combined",
        action="store_true",
        help="Skip RadEval combined() call and use single-metric outputs only.",
    )
    p.add_argument(
        "--score-radgraph-cmd",
        default="",
        help="Optional external command to compute RadGraph_F1; use placeholders {refs} and {hyps}.",
    )
    p.add_argument(
        "--score-green-cmd",
        default="",
        help="Optional external command to compute GREEN; use placeholders {refs} and {hyps}.",
    )
    p.add_argument("--score-ratescore", action="store_true", help="Also compute RaTEScore using local weights.")
    p.add_argument(
        "--score-ratescore-output",
        default="",
        help="Optional JSON path for RaTEScore-only output. Default: auto path near score output.",
    )
    p.add_argument(
        "--score-ratescore-details-output",
        default="",
        help="Optional JSONL path for per-sample RaTEScore details.",
    )
    p.add_argument(
        "--score-ratescore-weights-root",
        default="",
        help="Root dir containing BioLORD-2023-C and RaTE-NER-Deberta.",
    )
    p.add_argument("--score-ratescore-ner-model", default="", help="Optional explicit RaTE-NER-Deberta model dir.")
    p.add_argument("--score-ratescore-eval-model", default="", help="Optional explicit BioLORD-2023-C model dir.")
    p.add_argument(
        "--score-ratescore-affinity-matrix",
        default="long",
        help="RaTEScore affinity matrix: long, short, or path to custom json.",
    )
    p.add_argument("--score-ratescore-batch-size", type=int, default=8, help="RaTEScore batch size.")
    p.add_argument("--score-ratescore-cpu", action="store_true", help="Force RaTEScore to run on CPU.")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume run-all from existing outputs. For .jsonl output, skip case_ids already present.",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Parallel workers for --run-all case processing. 1 means sequential.",
    )
    p.add_argument(
        "--path-map",
        action="append",
        default=[],
        help="Optional path prefix mapping in form SRC=DST. Repeatable. Example: /data/project=/workspace/project",
    )
    p.add_argument(
        "--export-case-views",
        action="store_true",
        help="Export per-case original image and colored-bbox visualization aligned with score row order.",
    )
    p.add_argument(
        "--export-case-views-dir",
        default="",
        help="Optional export directory. Default: <output_root>/case_views_aligned",
    )
    p.add_argument(
        "--export-case-views-detector-jsonl",
        default="",
        help="Optional detector JSONL override for bbox drawing. Default uses resolved detector output JSONL.",
    )
    p.add_argument(
        "--export-case-views-used-only",
        action="store_true",
        help="When exporting case views, draw only regions that actually participated in generation.",
    )
    p.add_argument(
        "--export-case-views-from-prompt-bbox",
        action="store_true",
        help="When exporting case views, prefer region_codex_bbox_map (prompt-injected bbox) for drawing.",
    )
    return p.parse_args()


def load_rules(args: argparse.Namespace) -> list[Rule]:
    if not args.use_codex_rules:
        return []
    if not args.codex:
        raise ValueError("--codex is required when --use-codex-rules is set.")
    codex = ClinicalCodexStore(Path(expand_cli_path(args.codex))).load()
    if args.include_shadow_rules:
        return [r for r in codex.rules if r.status in {"active", "shadow"}]
    return [r for r in codex.rules if r.status == "active"]


def _load_retrieved_map(args: argparse.Namespace) -> dict[str, list[str]]:
    mode = str(getattr(args, "rule_selection", "all") or "all").strip().lower()
    if mode != "retrieved":
        return {}
    path = str(getattr(args, "retrieved_rules_jsonl", "") or "").strip()
    if not path:
        raise ValueError("--retrieved-rules-jsonl is required when --rule-selection retrieved.")
    return load_retrieved_rules(expand_cli_path(path))


def _sanitize_name(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_") or "case"


def _run_one(
    gen: ReportGenerator,
    sample: CaseSample,
    case_index: int,
    selected_rules: list[Rule],
    *,
    rule_selection_mode: str = "all",
    rule_selection_fallback_used: bool = False,
    proposer: FasterRCNNEvidenceProposer | None = None,
    artifact_dir: Path | None = None,
) -> dict:
    evidence_regions = []
    if proposer is not None and artifact_dir is not None:
        evidence_regions = propose_evidence_regions(
            case=sample,
            detector=proposer,
            output_dir=artifact_dir,
            top_k=int(proposer.cfg.top_k),
            suspected_anatomical_tags=None,
            suspicious_strict=False,
        )
        preview = [
            {
                "region_id": str(getattr(r, "region_id", "")),
                "anatomical_tag": str(getattr(r, "anatomical_tag", "")),
                "score": float(getattr(r, "score", 0.0) or 0.0),
                "priority": float(getattr(r, "priority", 0.0) or 0.0),
                "has_crop": bool(str(getattr(r, "crop_path", "") or "").strip()),
            }
            for r in (evidence_regions or [])[:3]
        ]
        print(
            f"[GEN-ONLY][DETECTOR] case={sample.case_id} "
            f"regions={len(evidence_regions or [])} preview={preview}"
        )
    result = gen.generate_from_evidence(
        sample=sample,
        selected_rules=selected_rules,
        evidence_regions=evidence_regions,
        region_observations=[],
    )
    result["case_id"] = sample.case_id
    result["case_index"] = case_index
    result["num_selected_rules"] = len(selected_rules)
    result["selected_rule_ids"] = [get_rule_id(r) for r in selected_rules]
    result["rule_mode"] = "with_codex" if selected_rules else "no_rules"
    result["rule_selection_mode"] = str(rule_selection_mode or "all")
    result["rule_selection_fallback_used"] = bool(rule_selection_fallback_used)
    result["retrieval_empty"] = bool(
        str(rule_selection_mode or "all").strip().lower() == "retrieved"
        and rule_selection_fallback_used
        and not selected_rules
    )
    if "prompt_snapshot" not in result:
        result["prompt_snapshot"] = ""
    result["has_prompt_snapshot"] = bool(str(result.get("prompt_snapshot", "")).strip())
    result["fixed_region_bbox_prior"] = True
    return result


def _compute_scores(
    refs: list[str],
    hyps: list[str],
    *,
    score_dir: Path,
    enable_radgraph: bool,
    enable_green: bool,
    run_combined: bool,
    green_shards: int,
    radgraph_shards: int,
) -> dict[str, Any]:
    if len(refs) != len(hyps):
        raise ValueError(f"refs/hyps mismatch: {len(refs)} vs {len(hyps)}")
    if not refs:
        return {"backend": "radeval", "success": False, "num_samples": 0, "metrics": {}, "warnings": ["no samples"]}
    return compute_radeval_scores(
        refs,
        hyps,
        output_dir=score_dir / "radeval_outputs",
        enable_chexbert=True,
        enable_radgraph=bool(enable_radgraph),
        enable_green=bool(enable_green),
        run_combined=bool(run_combined),
        green_shards=int(max(1, int(green_shards))),
        radgraph_shards=int(max(1, int(radgraph_shards))),
    )


def _compute_bleu_scores(refs: list[str], hyps: list[str]) -> dict[str, float]:
    from sacrebleu.metrics import BLEU

    bleu4 = BLEU(smooth_method="exp").corpus_score(hyps, [refs]).score
    bleu1 = BLEU(smooth_method="exp", effective_order=True, max_ngram_order=1).corpus_score(hyps, [refs]).score
    return {"B-1": float(bleu1), "B-4": float(bleu4)}


def _compute_rouge_l(refs: list[str], hyps: list[str]) -> dict[str, float]:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    vals = [scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)]
    return {"R-L": float(sum(vals) / max(1, len(vals)) * 100.0)}


def _compute_meteor(refs: list[str], hyps: list[str]) -> dict[str, float]:
    from nltk.translate.meteor_score import meteor_score

    vals = [meteor_score([r.split()], h.split()) for r, h in zip(refs, hyps)]
    return {"MTR": float(sum(vals) / max(1, len(vals)) * 100.0)}


def _compute_bertscore(refs: list[str], hyps: list[str], model_type: str) -> dict[str, float]:
    from pathlib import Path
    import bert_score as bert_score_pkg
    from bert_score import score as bertscore

    model_str = str(model_type or "").strip()
    use_local_model = bool(model_str) and Path(model_str).exists()

    kwargs: dict[str, Any] = dict(
        cands=hyps,
        refs=refs,
        lang="en",
        model_type=model_str,
        verbose=False,
    )

    if use_local_model:
        # Keep local weight loading, but use roberta-large baseline calibration to stay closer
        # to common paper-reported BERTScore settings.
        pkg_dir = Path(bert_score_pkg.__file__).resolve().parent
        baseline_candidates = [
            pkg_dir / "rescale_baseline" / "en" / "roberta-large.tsv",
            pkg_dir / "rescale_baseline" / "en" / "roberta-large.txt",
        ]
        baseline_path = next((str(p) for p in baseline_candidates if p.exists()), "")
        kwargs["num_layers"] = 17
        kwargs["rescale_with_baseline"] = True
        if baseline_path:
            kwargs["baseline_path"] = baseline_path
    else:
        kwargs["rescale_with_baseline"] = True

    p, r, f1 = bertscore(**kwargs)
    _ = p, r
    return {"BS": float(f1.mean().item() * 100.0)}


def _parse_external_metric_output(text: str, metric_name: str) -> dict[str, float]:
    s = (text or "").strip()
    if not s:
        raise ValueError(f"{metric_name}: empty output from external command")
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            for key in (metric_name, metric_name.lower(), "score", "f1", "value"):
                if key in obj:
                    return {metric_name: float(obj[key])}
    except Exception:
        pass

    m = re.search(r"(-?\d+(\.\d+)?)", s)
    if not m:
        raise ValueError(f"{metric_name}: cannot parse score from output")
    return {metric_name: float(m.group(1))}


def _compute_external_metric(metric_name: str, cmd_template: str, refs: list[str], hyps: list[str]) -> dict[str, float]:
    with tempfile.TemporaryDirectory() as td:
        refs_path = Path(td) / "refs.txt"
        hyps_path = Path(td) / "hyps.txt"
        refs_path.write_text("\n".join(refs) + "\n", encoding="utf-8")
        hyps_path.write_text("\n".join(hyps) + "\n", encoding="utf-8")
        cmd = str(cmd_template).format(refs=str(refs_path), hyps=str(hyps_path))
        argv = shlex.split(cmd, posix=(sys.platform != "win32"))
        proc = subprocess.run(argv, shell=False, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"{metric_name} command failed (code={proc.returncode}). "
                f"stdout={proc.stdout[:400]} stderr={proc.stderr[:400]}"
            )
        out = (proc.stdout or "").strip() or (proc.stderr or "").strip()
        return _parse_external_metric_output(out, metric_name)


def _resolve_ratescore_output_paths(
    *,
    score_out: Path,
    score_ratescore_output: str,
    score_ratescore_details_output: str,
) -> tuple[Path, Path | None]:
    if str(score_ratescore_output or "").strip():
        out_json = Path(expand_cli_path(score_ratescore_output))
    else:
        out_json = score_out.with_name(score_out.stem + "_ratescore.json")
    if str(score_ratescore_details_output or "").strip():
        out_details = Path(expand_cli_path(score_ratescore_details_output))
    else:
        out_details = out_json.with_name(out_json.stem + "_details.jsonl")
    return out_json, out_details


def _compute_ratescore_metric(
    *,
    cases_path: Path,
    preds_path: Path,
    score_out: Path,
    score_ratescore_output: str,
    score_ratescore_details_output: str,
    weights_root: str,
    ner_model: str,
    eval_model: str,
    affinity_matrix: str,
    batch_size: int,
    force_cpu: bool,
) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    if not (str(weights_root or "").strip() or (str(ner_model or "").strip() and str(eval_model or "").strip())):
        return {}, ["RaTEScore skipped: provide --score-ratescore-weights-root or both --score-ratescore-ner-model and --score-ratescore-eval-model"]
    out_json, out_details = _resolve_ratescore_output_paths(
        score_out=score_out,
        score_ratescore_output=score_ratescore_output,
        score_ratescore_details_output=score_ratescore_details_output,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if out_details is not None:
        out_details.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mace.cli.score_ratescore_only",
        "--cases",
        str(cases_path),
        "--preds",
        str(preds_path),
        "--output",
        str(out_json),
        "--affinity-matrix",
        str(affinity_matrix or "long"),
        "--batch-size",
        str(max(1, int(batch_size))),
    ]
    if str(weights_root or "").strip():
        cmd.extend(["--weights-root", str(expand_cli_path(weights_root))])
    if str(ner_model or "").strip():
        cmd.extend(["--ner-model", str(expand_cli_path(ner_model))])
    if str(eval_model or "").strip():
        cmd.extend(["--eval-model", str(expand_cli_path(eval_model))])
    if out_details is not None:
        cmd.extend(["--details-output", str(out_details)])
    if force_cpu:
        cmd.append("--cpu")
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        warnings.append(f"RaTEScore failed: {msg[:600]}")
        return {}, warnings
    try:
        payload = read_json(out_json)
    except Exception as exc:
        warnings.append(f"RaTEScore failed: cannot read output json: {exc}")
        return {}, warnings
    metrics = payload.get("metrics", {}) if isinstance(payload.get("metrics", {}), dict) else {}
    out: dict[str, Any] = {}
    if "RaTEScore" in metrics:
        out["RaTEScore"] = float(metrics["RaTEScore"])
    elif "ratescore" in metrics:
        out["RaTEScore"] = float(metrics["ratescore"])
    else:
        warnings.append("RaTEScore failed: metric key missing in score output")
    return out, warnings


def _compute_text_metrics(
    *,
    refs: list[str],
    hyps: list[str],
    score_meteor: bool,
    score_bertscore: bool,
    bertscore_model: str,
    score_radgraph_cmd: str,
    score_green_cmd: str,
) -> tuple[dict[str, Any], list[str]]:
    metrics: dict[str, Any] = {}
    warnings: list[str] = []

    try:
        metrics.update(_compute_bleu_scores(refs, hyps))
    except Exception as exc:
        warnings.append(f"BLEU failed: {exc}")

    try:
        metrics.update(_compute_rouge_l(refs, hyps))
    except Exception as exc:
        warnings.append(f"ROUGE-L failed: {exc}")

    if score_meteor:
        try:
            metrics.update(_compute_meteor(refs, hyps))
        except Exception as exc:
            warnings.append(f"METEOR failed: {exc}")

    if score_bertscore:
        if not str(bertscore_model or "").strip():
            warnings.append("BERTScore skipped: --bertscore-model is empty")
        else:
            try:
                metrics.update(_compute_bertscore(refs, hyps, bertscore_model))
            except Exception as exc:
                warnings.append(f"BERTScore failed: {exc}")

    if str(score_radgraph_cmd or "").strip():
        try:
            metrics.update(_compute_external_metric("RadGraph_F1", score_radgraph_cmd, refs, hyps))
        except Exception as exc:
            warnings.append(f"External RadGraph failed: {exc}")

    if str(score_green_cmd or "").strip():
        try:
            metrics.update(_compute_external_metric("GREEN", score_green_cmd, refs, hyps))
        except Exception as exc:
            warnings.append(f"External GREEN failed: {exc}")

    return metrics, warnings


def _resolve_score_output(output_path: Path, score_output_arg: str, run_all: bool) -> Path:
    if score_output_arg.strip():
        return Path(expand_cli_path(score_output_arg))
    if not run_all:
        if output_path.suffix.lower() == ".json":
            return output_path.with_name(output_path.stem + "_score.json")
        return output_path.parent / "score_summary.json"
    if output_path.suffix.lower() == ".jsonl":
        return output_path.with_name(output_path.stem + "_score.json")
    return output_path / "score_summary.json"


def _print_run_header(*, total: int, rule_count: int, mode: str, model_name: str) -> None:
    print(f"[generator-only][start] total={total} mode={mode} model={model_name} rules={rule_count}")


def _print_score_summary(score: dict[str, Any], score_out: Path) -> None:
    metrics = score.get("metrics", {}) if isinstance(score.get("metrics", {}), dict) else {}
    keys = [
        "f1chexbert_5_micro_f1",
        "f1chexbert_all_micro_f1",
        "f1chexbert_5_macro_f1",
        "f1chexbert_all_macro_f1",
        "f1chexbert_5_weighted_f1",
        "f1chexbert_all_weighted_f1",
        "radgraph_simple",
        "radgraph_partial",
        "radgraph_complete",
        "green",
        "B-1",
        "B-4",
        "R-L",
        "MTR",
        "BS",
        "RaTEScore",
        "RadGraph_F1",
        "GREEN",
    ]
    metric_line = " ".join([f"{k}={metrics[k]}" for k in keys if k in metrics])
    print(f"[generator-only][score] n={int(score.get('num_samples', 0))} {metric_line}".rstrip())
    if score.get("warnings"):
        for w in score["warnings"]:
            print(f"[generator-only][score][warn] {w}")
    print(f"[generator-only][score-saved] {score_out}")


def _load_existing_records_for_resume(out: Path) -> list[dict[str, Any]]:
    if out.suffix.lower() == ".jsonl":
        return read_jsonl(out)
    if out.is_dir():
        rows: list[dict[str, Any]] = []
        for fp in sorted(out.glob("*.json")):
            try:
                row = read_json(fp)
            except Exception:
                continue
            if isinstance(row, dict):
                rows.append(row)
        return rows
    return []


def _build_score_pairs(samples: list[CaseSample], records: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    entries = _build_score_entries(samples, records)
    refs = [str(x["reference_report"]) for x in entries]
    hyps = [str(x["pred_report"]) for x in entries]
    return refs, hyps


def _build_score_entries(samples: list[CaseSample], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    by_case_id = {s.case_id: s for s in samples}

    for rec in records:
        hyp = " ".join(str(rec.get("pred_report", "")).split())
        case_index = rec.get("case_index", None)
        sample = None
        case_id = str(rec.get("case_id", "")).strip()
        if isinstance(case_index, int) and 0 <= case_index < len(samples):
            sample = samples[case_index]
        if case_id:
            sample = sample or by_case_id.get(case_id)
        if sample is None:
            continue
        img_path = str(sample.image_path or sample.context.image_path or "").strip()
        used_ids = rec.get("used_evidence_region_ids", [])
        if not isinstance(used_ids, list):
            used_ids = []
        entries.append(
            {
                "case_id": sample.case_id,
                "case_index": int(case_index) if isinstance(case_index, int) else -1,
                "reference_report": " ".join(str(sample.ref_report or "").split()),
                "pred_report": hyp,
                "image_path": img_path,
                "used_evidence_region_ids": [str(x).strip() for x in used_ids if str(x).strip()],
                "region_codex_bbox_map": dict(rec.get("region_codex_bbox_map", {}) or {}),
            }
        )
    return entries


def _build_region_color_map() -> dict[int, tuple[int, int, int]]:
    colors: dict[int, tuple[int, int, int]] = {}
    for i in range(29):
        r, g, b = colorsys.hsv_to_rgb(float(i) / 29.0, 0.90, 1.00)
        colors[i + 1] = (int(b * 255), int(g * 255), int(r * 255))
    return colors


def _build_named_region_color_map(region_names: list[str]) -> dict[str, tuple[int, int, int]]:
    out: dict[str, tuple[int, int, int]] = {}
    uniq = [str(x).strip() for x in region_names if str(x).strip()]
    n = max(1, len(uniq))
    for i, name in enumerate(uniq):
        r, g, b = colorsys.hsv_to_rgb(float(i) / float(n), 0.90, 1.00)
        out[name] = (int(b * 255), int(g * 255), int(r * 255))
    return out


def _export_case_views(
    *,
    export_dir: Path,
    entries: list[dict[str, Any]],
    detector_jsonl_path: str,
    used_only: bool,
    from_prompt_bbox: bool,
) -> None:
    import cv2

    export_dir.mkdir(parents=True, exist_ok=True)
    case_rows_dir = export_dir / "rows"
    case_rows_dir.mkdir(parents=True, exist_ok=True)

    det_by_case: dict[str, dict[str, Any]] = {}
    det_jsonl = Path(detector_jsonl_path) if str(detector_jsonl_path).strip() else None
    if det_jsonl and det_jsonl.exists():
        for ln in det_jsonl.read_text(encoding="utf-8").splitlines():
            line = ln.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            cid = str(row.get("case_id", "")).strip()
            if cid and cid not in det_by_case:
                det_by_case[cid] = row

    colors = _build_region_color_map()
    color_rows: list[dict[str, Any]] = []
    for lid in range(1, 30):
        color_rows.append(
            {
                "label_id": lid,
                "anatomical_tag": REGION_NAMES_29[lid - 1] if 0 < lid <= len(REGION_NAMES_29) else "",
                "color_bgr": list(colors[lid]),
            }
        )
    prompt_region_names: list[str] = []
    for e in entries:
        mp = dict(e.get("region_codex_bbox_map", {}) or {})
        for k in mp.keys():
            name = str(k).strip()
            if name and name not in prompt_region_names:
                prompt_region_names.append(name)
    prompt_colors = _build_named_region_color_map(prompt_region_names)
    prompt_color_rows = [{"region_name": k, "color_bgr": list(v)} for k, v in prompt_colors.items()]
    write_json(
        export_dir / "color_region_map.json",
        {"label_color_map": color_rows, "prompt_bbox_color_map": prompt_color_rows},
    )

    manifest_rows: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries, start=1):
        case_id = str(entry.get("case_id", "")).strip()
        if not case_id:
            continue
        row_dir = case_rows_dir / f"{idx:06d}_{_sanitize_name(case_id)}"
        row_dir.mkdir(parents=True, exist_ok=True)

        original_out = row_dir / "original.png"
        bbox_out = row_dir / "bbox.png"
        image_path = str(entry.get("image_path", "")).strip()
        if image_path and Path(image_path).exists():
            shutil.copy2(image_path, original_out)
        det_row = det_by_case.get(case_id, {})
        used_region_ids = {str(x).strip().upper() for x in (entry.get("used_evidence_region_ids", []) or []) if str(x).strip()}
        used_label_ids: set[int] = set()
        for rid in used_region_ids:
            m = re.match(r"^R0*([0-9]+)$", rid)
            if not m:
                continue
            try:
                lid = int(m.group(1))
            except Exception:
                continue
            if 1 <= lid <= 29:
                used_label_ids.add(lid)
        draw_src = str(det_row.get("image_path", "")).strip() or image_path
        if draw_src and Path(draw_src).exists():
            img = cv2.imread(draw_src, cv2.IMREAD_UNCHANGED)
            if img is not None:
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                elif img.ndim == 3 and img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                prompt_bbox_map = dict(entry.get("region_codex_bbox_map", {}) or {})
                drawn_from_prompt = False
                if from_prompt_bbox and prompt_bbox_map:
                    for rname, box in prompt_bbox_map.items():
                        if not isinstance(box, (list, tuple)) or len(box) != 4:
                            continue
                        try:
                            x1, y1, x2, y2 = [int(float(v)) for v in box]
                        except Exception:
                            continue
                        name = str(rname).strip()
                        color = prompt_colors.get(name, (255, 255, 255))
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                        drawn_from_prompt = True
                if not drawn_from_prompt:
                    for det in det_row.get("detections", []) or []:
                        box = det.get("bbox", [])
                        if not isinstance(box, list) or len(box) != 4:
                            continue
                        try:
                            x1, y1, x2, y2 = [int(float(v)) for v in box]
                        except Exception:
                            continue
                        label_id = int(det.get("label_id", 0) or 0)
                        if used_only:
                            det_region_id = str(det.get("region_id", "")).strip().upper()
                            if det_region_id not in used_region_ids and label_id not in used_label_ids:
                                continue
                        color = colors.get(label_id, (255, 255, 255))
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.imwrite(str(bbox_out), img)

        manifest_rows.append(
            {
                "row_index": idx,
                "case_id": case_id,
                "case_index": int(entry.get("case_index", -1) or -1),
                "original_image": str(original_out),
                "bbox_image": str(bbox_out),
                "reference_report": str(entry.get("reference_report", "")),
                "pred_report": str(entry.get("pred_report", "")),
                "used_region_count": len(used_region_ids),
                "prompt_bbox_count": int(len(dict(entry.get("region_codex_bbox_map", {}) or {}))),
            }
        )

    manifest_path = export_dir / "aligned_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "row_index",
                "case_id",
                "case_index",
                "original_image",
                "bbox_image",
                "reference_report",
                "pred_report",
                "used_region_count",
                "prompt_bbox_count",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(
        f"[generator-only][export-case-views] rows={len(manifest_rows)} "
        f"used_only={bool(used_only)} from_prompt_bbox={bool(from_prompt_bbox)} "
        f"dir={export_dir} manifest={manifest_path}"
    )


def _maybe_export_case_views(
    *,
    enabled: bool,
    export_dir_arg: str,
    detector_jsonl_override: str,
    resolved_detector_output_jsonl: str,
    artifact_dir: Path,
    samples: list[CaseSample],
    records: list[dict[str, Any]],
    used_only: bool,
    from_prompt_bbox: bool,
) -> None:
    if not enabled:
        return
    export_dir = Path(expand_cli_path(export_dir_arg)) if str(export_dir_arg).strip() else (artifact_dir / "case_views_aligned")
    detector_jsonl_path = str(detector_jsonl_override or "").strip() or str(resolved_detector_output_jsonl or "").strip()
    if not detector_jsonl_path:
        print("[generator-only][export-case-views][warn] detector jsonl not found; bbox.png may be empty.")
    entries = _build_score_entries(samples, records)
    _export_case_views(
        export_dir=export_dir,
        entries=entries,
        detector_jsonl_path=detector_jsonl_path,
        used_only=bool(used_only),
        from_prompt_bbox=bool(from_prompt_bbox),
    )


def main() -> None:
    args = parse_args()
    started_ts = time.time()

    rows = read_jsonl(Path(expand_cli_path(args.cases)))
    path_mappings = parse_path_mappings(getattr(args, "path_map", []))
    if path_mappings:
        rows = [remap_case_row_paths(r, path_mappings) for r in rows]
    if not rows:
        raise ValueError(f"No cases found: {args.cases}")
    if args.run_all and args.max_cases and args.max_cases > 0:
        rows = rows[: args.max_cases]
    active_rules = load_rules(args)
    retrieved_map = _load_retrieved_map(args)

    out = Path(expand_cli_path(args.output))
    artifact_dir = out.parent if out.suffix.lower() in {".json", ".jsonl"} else out
    artifact_dir.mkdir(parents=True, exist_ok=True)
    tool_enabled_from_mode = str(args.tool_mode).strip().lower() == "one_shot"
    tool_enabled_from_flag = bool(args.use_anatomy_proposer)
    tool_enabled = bool(tool_enabled_from_mode or tool_enabled_from_flag)
    if tool_enabled_from_flag and not tool_enabled_from_mode:
        print(
            "[GEN-ONLY][WARN] --use-anatomy-proposer enabled while --tool-mode=off; "
            "detector/proposer will still run for compatibility."
        )

    resolved_detector_output_jsonl = ensure_detector_output_jsonl(
        use_anatomy_proposer=bool(tool_enabled),
        detector_output_jsonl=str(args.detector_output_jsonl or ""),
        detector_checkpoint=str(args.detector_checkpoint or ""),
        detector_input=str(args.detector_input or ""),
        cases_rows=rows,
        output_dir=artifact_dir,
        batch_size=int(args.detector_batch_size),
        score_threshold=float(args.detector_score_threshold),
        force_regenerate=bool(args.detector_refresh),
    )
    if tool_enabled:
        print(
            f"[GEN-ONLY][DETECTOR] mode=one_shot refresh={bool(args.detector_refresh)} "
            f"detector_output_jsonl={resolved_detector_output_jsonl}"
        )

    gen = ReportGenerator(
        APIGeneratorConfig(
            mode=args.mode,
            api_base=args.api_base,
            api_key=args.api_key,
            model_name=args.model_name,
            prompt_override=args.prompt,
            include_support_image=False,
            detector_tool_max_calls=0,
            fixed_region_prior_prompt=True,
            region_organized_prompt=bool(args.region_organized_prompt),
            fail_on_api_error=bool(args.fail_on_generator_error),
            timeout=args.timeout,
            retries=args.retries,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    )
    print(
        "[GEN-ONLY][MODE] "
        f"fixed_region_bbox_prior=True full_image_only=True dynamic_tool=False "
        f"region_organized_prompt={bool(args.region_organized_prompt)}"
    )

    proposer = None
    if tool_enabled:
        proposer = FasterRCNNEvidenceProposer(
            FasterRCNNProposerConfig(
                detector_checkpoint=expand_cli_path(args.detector_checkpoint),
                detector_config=expand_cli_path(args.detector_config),
                detector_output_jsonl=resolved_detector_output_jsonl,
                top_k=int(args.region_top_k),
                save_region_crops=bool(args.save_region_crops),
            )
        )

    def _resolve_case_rules(sample: CaseSample, case_index: int) -> tuple[list[Rule], bool]:
        return select_rules_for_case(active_rules, sample, args, retrieved_map, case_index)

    if not args.run_all:
        if args.case_index < 0 or args.case_index >= len(rows):
            raise IndexError(f"--case-index out of range: {args.case_index}, total={len(rows)}")
        sample = CaseSample.from_dict(rows[args.case_index])
        case_rules, selection_fallback = _resolve_case_rules(sample, args.case_index)
        result = _run_one(
            gen,
            sample,
            args.case_index,
            case_rules,
            rule_selection_mode=str(args.rule_selection or "all"),
            rule_selection_fallback_used=bool(selection_fallback),
            proposer=proposer,
            artifact_dir=artifact_dir,
        )
        write_json(out, result)
        print(f"[generator-only][done] case_index={args.case_index} case_id={sample.case_id}")
        print(result["pred_report"])
        print(f"[generator-only][saved] {out}")
        if args.score:
            refs = [" ".join(str(sample.ref_report or "").split())]
            hyps = [" ".join(str(result.get("pred_report", "")).split())]
            score = _compute_scores(
                refs,
                hyps,
                score_dir=artifact_dir,
                enable_radgraph=not bool(args.score_disable_radgraph),
                enable_green=bool(args.score_enable_green),
                run_combined=not bool(args.score_skip_combined),
                green_shards=int(args.score_green_shards),
                radgraph_shards=int(args.score_radgraph_shards),
            )
            text_metrics, text_warnings = _compute_text_metrics(
                refs=refs,
                hyps=hyps,
                score_meteor=bool(args.score_meteor),
                score_bertscore=bool(args.score_bertscore),
                bertscore_model=str(args.bertscore_model or ""),
                score_radgraph_cmd=str(args.score_radgraph_cmd or ""),
                score_green_cmd=str(args.score_green_cmd or ""),
            )
            score["metrics"] = {**dict(score.get("metrics", {}) or {}), **text_metrics}
            if text_warnings:
                score["warnings"] = list(score.get("warnings", []) or []) + text_warnings
            score_out = _resolve_score_output(out, args.score_output, run_all=False)
            if bool(args.score_ratescore):
                ratescore_metrics, ratescore_warnings = _compute_ratescore_metric(
                    cases_path=Path(expand_cli_path(args.cases)),
                    preds_path=out,
                    score_out=score_out,
                    score_ratescore_output=str(args.score_ratescore_output or ""),
                    score_ratescore_details_output=str(args.score_ratescore_details_output or ""),
                    weights_root=str(args.score_ratescore_weights_root or ""),
                    ner_model=str(args.score_ratescore_ner_model or ""),
                    eval_model=str(args.score_ratescore_eval_model or ""),
                    affinity_matrix=str(args.score_ratescore_affinity_matrix or "long"),
                    batch_size=int(args.score_ratescore_batch_size),
                    force_cpu=bool(args.score_ratescore_cpu),
                )
                score["metrics"] = {**dict(score.get("metrics", {}) or {}), **ratescore_metrics}
                if ratescore_warnings:
                    score["warnings"] = list(score.get("warnings", []) or []) + ratescore_warnings
            write_json(score_out, score)
            _print_score_summary(score, score_out)
        _maybe_export_case_views(
            enabled=bool(args.export_case_views),
            export_dir_arg=str(args.export_case_views_dir or ""),
            detector_jsonl_override=str(args.export_case_views_detector_jsonl or ""),
            resolved_detector_output_jsonl=str(resolved_detector_output_jsonl or ""),
            artifact_dir=artifact_dir,
            samples=[sample],
            records=[result],
            used_only=bool(args.export_case_views_used_only),
            from_prompt_bbox=bool(args.export_case_views_from_prompt_bbox),
        )
        return

    samples = [CaseSample.from_dict(r) for r in rows]
    total = len(samples)
    all_records: list[dict[str, Any]] = []
    done_case_ids: set[str] = set()
    if args.resume:
        all_records = _load_existing_records_for_resume(out)
        done_case_ids = {str(r.get("case_id", "")).strip() for r in all_records if str(r.get("case_id", "")).strip()}
        if all_records:
            print(f"[generator-only][resume] loaded={len(all_records)} unique_case_ids={len(done_case_ids)} from={out}")
    _print_run_header(total=total, rule_count=len(active_rules), mode=args.mode, model_name=args.model_name)
    if out.suffix.lower() == ".jsonl":
        all_rows: list[dict] = list(all_records)
        processed = len(done_case_ids)
        pending: list[tuple[int, CaseSample]] = [
            (i, sample) for i, sample in enumerate(samples) if sample.case_id not in done_case_ids
        ]
        workers = max(1, int(args.num_workers))
        if workers <= 1:
            for i, sample in pending:
                case_rules, selection_fallback = _resolve_case_rules(sample, i)
                rec = _run_one(
                    gen,
                    sample,
                    i,
                    case_rules,
                    rule_selection_mode=str(args.rule_selection or "all"),
                    rule_selection_fallback_used=bool(selection_fallback),
                    proposer=proposer,
                    artifact_dir=artifact_dir,
                )
                all_rows.append(rec)
                all_records.append(rec)
                done_case_ids.add(sample.case_id)
                processed += 1
                if (args.progress_every > 0 and processed % args.progress_every == 0) or processed == total:
                    elapsed = max(0.0, time.time() - started_ts)
                    avg_case = elapsed / processed if processed else 0.0
                    eta = max(0.0, avg_case * (total - processed))
                    print(
                        f"[generator-only][progress] {processed}/{total} "
                        f"elapsed={_fmt_seconds(elapsed)} avg={avg_case:.2f}s/case eta={_fmt_seconds(eta)}"
                    )
        else:
            print(f"[generator-only][parallel] num_workers={workers} pending_cases={len(pending)}")
            selection_cache = {
                sample.case_id: _resolve_case_rules(sample, i)
                for i, sample in pending
            }
            with ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {
                    ex.submit(
                        _run_one,
                        gen,
                        sample,
                        i,
                        selection_cache[sample.case_id][0],
                        rule_selection_mode=str(args.rule_selection or "all"),
                        rule_selection_fallback_used=bool(selection_cache[sample.case_id][1]),
                        proposer=proposer,
                        artifact_dir=artifact_dir,
                    ): (i, sample.case_id)
                    for i, sample in pending
                }
                for fut in as_completed(fut_map):
                    i, cid = fut_map[fut]
                    try:
                        rec = fut.result()
                    except Exception as exc:
                        raise RuntimeError(f"Case failed in parallel worker: index={i} case_id={cid} err={exc}") from exc
                    all_rows.append(rec)
                    all_records.append(rec)
                    done_case_ids.add(cid)
                    processed += 1
                    if (args.progress_every > 0 and processed % args.progress_every == 0) or processed == total:
                        elapsed = max(0.0, time.time() - started_ts)
                        avg_case = elapsed / processed if processed else 0.0
                        eta = max(0.0, avg_case * (total - processed))
                        print(
                            f"[generator-only][progress] {processed}/{total} "
                            f"elapsed={_fmt_seconds(elapsed)} avg={avg_case:.2f}s/case eta={_fmt_seconds(eta)}"
                        )
            # Keep deterministic output order by case_index.
            all_rows.sort(key=lambda x: int(x.get("case_index", 0)))
        write_jsonl(out, all_rows)
        print(f"[generator-only][saved] {out}")
        if args.score:
            refs, hyps = _build_score_pairs(samples, all_records)
            score = _compute_scores(
                refs,
                hyps,
                score_dir=artifact_dir,
                enable_radgraph=not bool(args.score_disable_radgraph),
                enable_green=bool(args.score_enable_green),
                run_combined=not bool(args.score_skip_combined),
                green_shards=int(args.score_green_shards),
                radgraph_shards=int(args.score_radgraph_shards),
            )
            text_metrics, text_warnings = _compute_text_metrics(
                refs=refs,
                hyps=hyps,
                score_meteor=bool(args.score_meteor),
                score_bertscore=bool(args.score_bertscore),
                bertscore_model=str(args.bertscore_model or ""),
                score_radgraph_cmd=str(args.score_radgraph_cmd or ""),
                score_green_cmd=str(args.score_green_cmd or ""),
            )
            score["metrics"] = {**dict(score.get("metrics", {}) or {}), **text_metrics}
            if text_warnings:
                score["warnings"] = list(score.get("warnings", []) or []) + text_warnings
            score_out = _resolve_score_output(out, args.score_output, run_all=True)
            if bool(args.score_ratescore):
                ratescore_metrics, ratescore_warnings = _compute_ratescore_metric(
                    cases_path=Path(expand_cli_path(args.cases)),
                    preds_path=out,
                    score_out=score_out,
                    score_ratescore_output=str(args.score_ratescore_output or ""),
                    score_ratescore_details_output=str(args.score_ratescore_details_output or ""),
                    weights_root=str(args.score_ratescore_weights_root or ""),
                    ner_model=str(args.score_ratescore_ner_model or ""),
                    eval_model=str(args.score_ratescore_eval_model or ""),
                    affinity_matrix=str(args.score_ratescore_affinity_matrix or "long"),
                    batch_size=int(args.score_ratescore_batch_size),
                    force_cpu=bool(args.score_ratescore_cpu),
                )
                score["metrics"] = {**dict(score.get("metrics", {}) or {}), **ratescore_metrics}
                if ratescore_warnings:
                    score["warnings"] = list(score.get("warnings", []) or []) + ratescore_warnings
            write_json(score_out, score)
            _print_score_summary(score, score_out)
        _maybe_export_case_views(
            enabled=bool(args.export_case_views),
            export_dir_arg=str(args.export_case_views_dir or ""),
            detector_jsonl_override=str(args.export_case_views_detector_jsonl or ""),
            resolved_detector_output_jsonl=str(resolved_detector_output_jsonl or ""),
            artifact_dir=artifact_dir,
            samples=samples,
            records=all_records,
            used_only=bool(args.export_case_views_used_only),
            from_prompt_bbox=bool(args.export_case_views_from_prompt_bbox),
        )
        return

    out.mkdir(parents=True, exist_ok=True)
    processed = len(done_case_ids)
    pending: list[tuple[int, CaseSample]] = [
        (i, sample) for i, sample in enumerate(samples) if sample.case_id not in done_case_ids
    ]
    workers = max(1, int(args.num_workers))
    if workers <= 1:
        for i, sample in pending:
            case_rules, selection_fallback = _resolve_case_rules(sample, i)
            rec = _run_one(
                gen,
                sample,
                i,
                case_rules,
                rule_selection_mode=str(args.rule_selection or "all"),
                rule_selection_fallback_used=bool(selection_fallback),
                proposer=proposer,
                artifact_dir=artifact_dir,
            )
            all_records.append(rec)
            name = f"{i:05d}_{_sanitize_name(sample.case_id)}.json"
            write_json(out / name, rec)
            done_case_ids.add(sample.case_id)
            processed += 1
            if (args.progress_every > 0 and processed % args.progress_every == 0) or processed == total:
                elapsed = max(0.0, time.time() - started_ts)
                avg_case = elapsed / processed if processed else 0.0
                eta = max(0.0, avg_case * (total - processed))
                print(
                    f"[generator-only][progress] {processed}/{total} "
                    f"elapsed={_fmt_seconds(elapsed)} avg={avg_case:.2f}s/case eta={_fmt_seconds(eta)}"
                )
    else:
        print(f"[generator-only][parallel] num_workers={workers} pending_cases={len(pending)}")
        selection_cache = {
            sample.case_id: _resolve_case_rules(sample, i)
            for i, sample in pending
        }
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {
                ex.submit(
                    _run_one,
                    gen,
                    sample,
                    i,
                    selection_cache[sample.case_id][0],
                    rule_selection_mode=str(args.rule_selection or "all"),
                    rule_selection_fallback_used=bool(selection_cache[sample.case_id][1]),
                    proposer=proposer,
                    artifact_dir=artifact_dir,
                ): (i, sample.case_id)
                for i, sample in pending
            }
            for fut in as_completed(fut_map):
                i, cid = fut_map[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    raise RuntimeError(f"Case failed in parallel worker: index={i} case_id={cid} err={exc}") from exc
                all_records.append(rec)
                name = f"{i:05d}_{_sanitize_name(cid)}.json"
                write_json(out / name, rec)
                done_case_ids.add(cid)
                processed += 1
                if (args.progress_every > 0 and processed % args.progress_every == 0) or processed == total:
                    elapsed = max(0.0, time.time() - started_ts)
                    avg_case = elapsed / processed if processed else 0.0
                    eta = max(0.0, avg_case * (total - processed))
                    print(
                        f"[generator-only][progress] {processed}/{total} "
                        f"elapsed={_fmt_seconds(elapsed)} avg={avg_case:.2f}s/case eta={_fmt_seconds(eta)}"
                    )
    print(f"[generator-only][saved] {out}")
    if args.score:
        refs, hyps = _build_score_pairs(samples, all_records)
        score = _compute_scores(
            refs,
            hyps,
            score_dir=artifact_dir,
            enable_radgraph=not bool(args.score_disable_radgraph),
            enable_green=bool(args.score_enable_green),
            run_combined=not bool(args.score_skip_combined),
            green_shards=int(args.score_green_shards),
            radgraph_shards=int(args.score_radgraph_shards),
        )
        text_metrics, text_warnings = _compute_text_metrics(
            refs=refs,
            hyps=hyps,
            score_meteor=bool(args.score_meteor),
            score_bertscore=bool(args.score_bertscore),
            bertscore_model=str(args.bertscore_model or ""),
            score_radgraph_cmd=str(args.score_radgraph_cmd or ""),
            score_green_cmd=str(args.score_green_cmd or ""),
        )
        score["metrics"] = {**dict(score.get("metrics", {}) or {}), **text_metrics}
        if text_warnings:
            score["warnings"] = list(score.get("warnings", []) or []) + text_warnings
        score_out = _resolve_score_output(out, args.score_output, run_all=True)
        if bool(args.score_ratescore):
            ratescore_metrics, ratescore_warnings = _compute_ratescore_metric(
                cases_path=Path(expand_cli_path(args.cases)),
                preds_path=out,
                score_out=score_out,
                score_ratescore_output=str(args.score_ratescore_output or ""),
                score_ratescore_details_output=str(args.score_ratescore_details_output or ""),
                weights_root=str(args.score_ratescore_weights_root or ""),
                ner_model=str(args.score_ratescore_ner_model or ""),
                eval_model=str(args.score_ratescore_eval_model or ""),
                affinity_matrix=str(args.score_ratescore_affinity_matrix or "long"),
                batch_size=int(args.score_ratescore_batch_size),
                force_cpu=bool(args.score_ratescore_cpu),
            )
            score["metrics"] = {**dict(score.get("metrics", {}) or {}), **ratescore_metrics}
            if ratescore_warnings:
                score["warnings"] = list(score.get("warnings", []) or []) + ratescore_warnings
        write_json(score_out, score)
        _print_score_summary(score, score_out)
    _maybe_export_case_views(
        enabled=bool(args.export_case_views),
        export_dir_arg=str(args.export_case_views_dir or ""),
        detector_jsonl_override=str(args.export_case_views_detector_jsonl or ""),
        resolved_detector_output_jsonl=str(resolved_detector_output_jsonl or ""),
        artifact_dir=artifact_dir,
        samples=samples,
        records=all_records,
        used_only=bool(args.export_case_views_used_only),
        from_prompt_bbox=bool(args.export_case_views_from_prompt_bbox),
    )


if __name__ == "__main__":
    main()





