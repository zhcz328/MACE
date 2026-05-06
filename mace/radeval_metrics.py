from __future__ import annotations

import csv
import gc
import importlib.metadata
import json
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_to_jsonable(data), f, ensure_ascii=False, indent=2)


def _write_input_csv(path: Path, refs: List[str], hyps: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["reference_report", "pred_report"])
        w.writeheader()
        for ref, hyp in zip(refs, hyps):
            w.writerow(
                {
                    "reference_report": str(ref or ""),
                    "pred_report": str(hyp or ""),
                }
            )


def _normalize_report_for_radeval(text: str) -> str:
    t = " ".join(str(text or "").split())
    if not t:
        return ""
    # Remove common section headers that may hurt label extraction consistency.
    t = re.sub(r"(?i)\bfindings\s*:\s*", "", t)
    t = re.sub(r"(?i)\bimpression\s*:\s*", "", t)
    # Remove duplicated punctuation spacing.
    t = re.sub(r"\s*([,.;:])\s*", r"\1 ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _extract_summary(result: Dict[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "success": True,
        "available_keys": list(result.keys()) if isinstance(result, dict) else [],
        "metrics": {},
    }
    if not isinstance(result, dict):
        return summary
    for key in (
        "radgraph_simple",
        "radgraph_partial",
        "radgraph_complete",
        "green",
        "f1chexbert_5_micro_f1",
        "f1chexbert_all_micro_f1",
        "f1chexbert_5_macro_f1",
        "f1chexbert_all_macro_f1",
        "f1chexbert_5_weighted_f1",
        "f1chexbert_all_weighted_f1",
    ):
        if key in result:
            summary["metrics"][key] = result[key]
    return summary


def _candidate_download_roots() -> List[Path]:
    here = Path(__file__).resolve()
    env_root = str(os.getenv("MACE_DOWNLOADS_ROOT", "")).strip()
    candidates = [
        Path(env_root) if env_root else None,
        Path.cwd() / "downloads",
        Path.cwd().parent / "downloads",
        here.parent / "downloads",
        here.parent.parent / "downloads",
        here.parent.parent.parent / "downloads",
    ]
    out: List[Path] = []
    seen: set[str] = set()
    for p in candidates:
        if p is None:
            continue
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if p.exists() and p.is_dir():
            out.append(p)
    return out


def _ensure_local_metric_resources() -> Dict[str, str]:
    root = None
    for cand in _candidate_download_roots():
        if (cand / "bert-base-uncased").exists() or (cand / "nltk_data").exists() or (cand / "RRG_scorers").exists():
            root = cand
            break
    if root is None:
        return {}

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    nltk_dir = root / "nltk_data"
    if nltk_dir.exists():
        os.environ.setdefault("NLTK_DATA", str(nltk_dir))

    # RadEval and transformers may use model IDs rather than explicit paths.
    # Create lightweight alias paths in the working directory so local resolution wins
    # before any network fetch is attempted.
    alias_pairs = [
        ("bert-base-uncased", root / "bert-base-uncased"),
        ("BiomedVLP-CXR-BERT-general", root / "BiomedVLP-CXR-BERT-general"),
        ("GREEN-RadLlama2-7b", root / "GREEN-RadLlama2-7b"),
        ("RRG_scorers", root / "RRG_scorers"),
    ]
    repo_alias_pairs = [
        ("microsoft/BiomedVLP-CXR-BERT-general", root / "BiomedVLP-CXR-BERT-general"),
        ("StanfordAIMI/RRG_scorers", root / "RRG_scorers"),
        ("StanfordAIMI/GREEN-radllama2-7b", root / "GREEN-RadLlama2-7b"),
    ]

    created: Dict[str, str] = {"downloads_root": str(root)}
    cwd = Path.cwd()
    for alias_name, src in alias_pairs:
        if not src.exists():
            continue
        dst = cwd / alias_name
        try:
            if dst.exists() or dst.is_symlink():
                created[alias_name] = str(dst)
                continue
            dst.symlink_to(src, target_is_directory=src.is_dir())
            created[alias_name] = str(dst)
        except Exception:
            # Fallback: local resolution may still work when callers use absolute paths later.
            created[f"{alias_name}_source"] = str(src)

    for alias_name, src in repo_alias_pairs:
        if not src.exists():
            continue
        dst = cwd / alias_name
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() or dst.is_symlink():
                created[alias_name] = str(dst)
                continue
            dst.symlink_to(src, target_is_directory=src.is_dir())
            created[alias_name] = str(dst)
        except Exception:
            created[f"{alias_name}_source"] = str(src)

    # Patch hub / NLTK calls before RadEval imports them.
    try:
        import huggingface_hub

        if not bool(getattr(huggingface_hub, "_mace_local_patch_installed", False)):
            orig_hf_hub_download = huggingface_hub.hf_hub_download

            repo_map = {
                "StanfordAIMI/RRG_scorers": root / "RRG_scorers",
                "StanfordAIMI/GREEN-radllama2-7b": root / "GREEN-RadLlama2-7b",
                "microsoft/BiomedVLP-CXR-BERT-general": root / "BiomedVLP-CXR-BERT-general",
            }

            def _patched_hf_hub_download(repo_id: str, filename: str | None = None, *args, **kwargs):
                base = repo_map.get(str(repo_id or "").strip())
                if base is not None and base.exists():
                    if filename:
                        cand = base / str(filename)
                        if cand.exists():
                            return str(cand)
                    if base.is_file():
                        return str(base)
                return orig_hf_hub_download(repo_id=repo_id, filename=filename, *args, **kwargs)

            huggingface_hub.hf_hub_download = _patched_hf_hub_download
            setattr(huggingface_hub, "_mace_local_patch_installed", True)
            created["hf_hub_download_patched"] = "1"
    except Exception as exc:
        created["hf_hub_download_patch_error"] = str(exc)

    try:
        import nltk

        if not bool(getattr(nltk, "_mace_local_patch_installed", False)):
            orig_nltk_download = nltk.download

            def _patched_nltk_download(name, *args, **kwargs):
                try:
                    target = str(name or "").strip()
                    if target:
                        for probe in (
                            f"tokenizers/{target}",
                            target,
                        ):
                            try:
                                nltk.data.find(probe)
                                return True
                            except Exception:
                                pass
                except Exception:
                    pass
                return orig_nltk_download(name, *args, **kwargs)

            nltk.download = _patched_nltk_download
            setattr(nltk, "_mace_local_patch_installed", True)
            created["nltk_download_patched"] = "1"
    except Exception as exc:
        created["nltk_download_patch_error"] = str(exc)
    return created


def _run_single_metric(metric_name: str, refs: List[str], hyps: List[str], *, do_details: bool, do_per_sample: bool) -> Dict[str, Any]:
    _ensure_local_metric_resources()
    from RadEval.RadEval import RadEval

    metric_flags = {
        "chexbert": dict(do_f1chexbert=True, do_radgraph=False, do_green=False),
        "radgraph": dict(do_f1chexbert=False, do_radgraph=True, do_green=False),
        "green": dict(do_f1chexbert=False, do_radgraph=False, do_green=True),
    }
    payload: Dict[str, Any] = {
        "metric": metric_name,
        "success": False,
        "result_keys": None,
        "result": None,
        "error_type": None,
        "error_message": None,
        "traceback": None,
    }
    try:
        evaluator = RadEval(
            do_f1chexbert=metric_flags[metric_name]["do_f1chexbert"],
            do_radgraph=metric_flags[metric_name]["do_radgraph"],
            do_green=metric_flags[metric_name]["do_green"],
            do_details=do_details,
            do_per_sample=do_per_sample,
        )
        results = evaluator(refs=refs, hyps=hyps)
        payload["success"] = True
        payload["result_keys"] = list(results.keys()) if isinstance(results, dict) else None
        payload["result"] = results
    except Exception as exc:
        payload["error_type"] = type(exc).__name__
        payload["error_message"] = str(exc)
        payload["traceback"] = traceback.format_exc()
    return payload


def _run_green_sharded(
    refs: List[str],
    hyps: List[str],
    *,
    green_shards: int,
    do_details: bool,
    do_per_sample: bool,
) -> Dict[str, Any]:
    n = max(1, int(green_shards))
    total = len(refs)
    if total == 0:
        return {
            "metric": "green",
            "success": False,
            "result_keys": None,
            "result": None,
            "error_type": "EmptyInput",
            "error_message": "No samples for GREEN sharded scoring.",
            "traceback": None,
            "shard_results": [],
        }
    if n <= 1 or total == 1:
        return _run_single_metric("green", refs, hyps, do_details=do_details, do_per_sample=do_per_sample)

    shard_size = max(1, (total + n - 1) // n)
    shard_payloads: List[Dict[str, Any]] = []
    shard_rows: List[Dict[str, Any]] = []
    weighted_sum = 0.0
    weighted_count = 0

    for i in range(0, total, shard_size):
        j = min(total, i + shard_size)
        shard_refs = refs[i:j]
        shard_hyps = hyps[i:j]
        p = _run_single_metric("green", shard_refs, shard_hyps, do_details=do_details, do_per_sample=do_per_sample)
        shard_payloads.append(p)
        size = len(shard_refs)
        row: Dict[str, Any] = {"shard_index": len(shard_rows), "start": i, "end": j, "size": size, "success": bool(p.get("success", False))}
        green_val = None
        if p.get("success", False) and isinstance(p.get("result", {}), dict):
            green_val = p["result"].get("green", None)
            try:
                if green_val is not None:
                    weighted_sum += float(green_val) * float(size)
                    weighted_count += int(size)
                    row["green"] = float(green_val)
            except Exception:
                green_val = None
        if green_val is None:
            row["error_message"] = p.get("error_message", "")
        shard_rows.append(row)

    success = weighted_count > 0
    if success:
        green_score = float(weighted_sum / float(max(1, weighted_count)))
        result = {"green": green_score, "green_sharded": {"num_shards": len(shard_rows), "shards": shard_rows}}
        return {
            "metric": "green",
            "success": True,
            "result_keys": list(result.keys()),
            "result": result,
            "error_type": None,
            "error_message": None,
            "traceback": None,
            "shard_results": shard_payloads,
        }
    return {
        "metric": "green",
        "success": False,
        "result_keys": None,
        "result": None,
        "error_type": "AllShardsFailed",
        "error_message": "GREEN sharded scoring failed on all shards.",
        "traceback": None,
        "shard_results": shard_payloads,
        "shard_rows": shard_rows,
    }


def _cleanup_cuda_memory() -> None:
    """Best-effort CUDA/GC cleanup between heavy metrics."""
    try:
        import torch

        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    except Exception:
        pass
    gc.collect()


def _run_radgraph_sharded(
    refs: List[str],
    hyps: List[str],
    *,
    radgraph_shards: int,
    do_details: bool,
    do_per_sample: bool,
) -> Dict[str, Any]:
    n = max(1, int(radgraph_shards))
    total = len(refs)
    if total == 0:
        return {
            "metric": "radgraph",
            "success": False,
            "result_keys": None,
            "result": None,
            "error_type": "EmptyInput",
            "error_message": "No samples for RadGraph sharded scoring.",
            "traceback": None,
            "shard_results": [],
        }
    if n <= 1 or total == 1:
        return _run_single_metric("radgraph", refs, hyps, do_details=do_details, do_per_sample=do_per_sample)

    shard_size = max(1, (total + n - 1) // n)
    shard_payloads: List[Dict[str, Any]] = []
    shard_rows: List[Dict[str, Any]] = []
    weighted_simple = 0.0
    weighted_partial = 0.0
    weighted_complete = 0.0
    weighted_count = 0

    for i in range(0, total, shard_size):
        j = min(total, i + shard_size)
        shard_refs = refs[i:j]
        shard_hyps = hyps[i:j]
        _cleanup_cuda_memory()
        p = _run_single_metric("radgraph", shard_refs, shard_hyps, do_details=do_details, do_per_sample=do_per_sample)
        shard_payloads.append(p)
        size = len(shard_refs)
        row: Dict[str, Any] = {"shard_index": len(shard_rows), "start": i, "end": j, "size": size, "success": bool(p.get("success", False))}
        if p.get("success", False) and isinstance(p.get("result", {}), dict):
            rs = p["result"]
            try:
                v_simple = rs.get("radgraph_simple", None)
                v_partial = rs.get("radgraph_partial", None)
                v_complete = rs.get("radgraph_complete", None)
                if v_simple is not None:
                    weighted_simple += float(v_simple) * float(size)
                    row["radgraph_simple"] = float(v_simple)
                if v_partial is not None:
                    weighted_partial += float(v_partial) * float(size)
                    row["radgraph_partial"] = float(v_partial)
                if v_complete is not None:
                    weighted_complete += float(v_complete) * float(size)
                    row["radgraph_complete"] = float(v_complete)
                weighted_count += int(size)
            except Exception:
                row["error_message"] = "numeric parse failed for shard metrics"
        else:
            row["error_message"] = p.get("error_message", "")
        shard_rows.append(row)
        _cleanup_cuda_memory()

    success = weighted_count > 0
    if success:
        result = {
            "radgraph_simple": float(weighted_simple / float(max(1, weighted_count))),
            "radgraph_partial": float(weighted_partial / float(max(1, weighted_count))),
            "radgraph_complete": float(weighted_complete / float(max(1, weighted_count))),
            "radgraph_sharded": {"num_shards": len(shard_rows), "shards": shard_rows},
        }
        return {
            "metric": "radgraph",
            "success": True,
            "result_keys": list(result.keys()),
            "result": result,
            "error_type": None,
            "error_message": None,
            "traceback": None,
            "shard_results": shard_payloads,
        }
    return {
        "metric": "radgraph",
        "success": False,
        "result_keys": None,
        "result": None,
        "error_type": "AllShardsFailed",
        "error_message": "RadGraph sharded scoring failed on all shards.",
        "traceback": None,
        "shard_results": shard_payloads,
        "shard_rows": shard_rows,
    }


def compute_radeval_scores(
    refs: List[str],
    hyps: List[str],
    *,
    output_dir: Path,
    do_details: bool = False,
    do_per_sample: bool = False,
    use_raw_text: bool = True,
    enable_chexbert: bool = True,
    enable_radgraph: bool = True,
    enable_green: bool = False,
    run_combined: bool = True,
    green_shards: int = 1,
    radgraph_shards: int = 1,
) -> Dict[str, Any]:
    resource_info = _ensure_local_metric_resources()
    if len(refs) != len(hyps):
        raise ValueError(f"refs/hyps mismatch: {len(refs)} vs {len(hyps)}")

    refs_raw = [" ".join(str(x or "").split()) for x in refs]
    hyps_raw = [" ".join(str(x or "").split()) for x in hyps]
    refs_norm = [_normalize_report_for_radeval(x) for x in refs_raw]
    hyps_norm = [_normalize_report_for_radeval(x) for x in hyps_raw]
    if use_raw_text:
        refs_eval = refs_raw
        hyps_eval = hyps_raw
        text_mode = "raw"
    else:
        refs_eval = refs_norm
        hyps_eval = hyps_norm
        text_mode = "normalized"
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    input_csv = outdir / "radeval_input.csv"
    raw_input_csv = outdir / "radeval_input_raw.csv"
    normalized_input_csv = outdir / "radeval_input_normalized.csv"
    _write_input_csv(input_csv, refs_eval, hyps_eval)
    _write_input_csv(raw_input_csv, refs_raw, hyps_raw)
    _write_input_csv(normalized_input_csv, refs_norm, hyps_norm)

    empty_ref_count = sum(1 for x in refs_eval if not str(x or "").strip())
    empty_hyp_count = sum(1 for x in hyps_eval if not str(x or "").strip())
    both_empty_count = sum(
        1 for r, h in zip(refs_eval, hyps_eval) if (not str(r or "").strip()) and (not str(h or "").strip())
    )
    try:
        radeval_version = importlib.metadata.version("RadEval")
    except Exception:
        radeval_version = "unknown"
    python_version = sys.version.split(" ", 1)[0]

    manifest = {
        "backend": "radeval",
        "num_samples": len(refs_eval),
        "input_csv": str(input_csv),
        "input_csv_raw": str(raw_input_csv),
        "input_csv_normalized": str(normalized_input_csv),
        "do_details": bool(do_details),
        "do_per_sample": bool(do_per_sample),
        "text_mode": text_mode,
        "metrics_enabled": {
            "chexbert": bool(enable_chexbert),
            "radgraph": bool(enable_radgraph),
            "green": bool(enable_green),
        },
        "run_combined": bool(run_combined),
        "green_shards": int(max(1, int(green_shards))),
        "radgraph_shards": int(max(1, int(radgraph_shards))),
        "preprocessing_applied": [] if use_raw_text else ["strip_findings_impression_headers", "punctuation_spacing_cleanup"],
        "empty_ref_count": int(empty_ref_count),
        "empty_hyp_count": int(empty_hyp_count),
        "both_empty_count": int(both_empty_count),
        "versions": {
            "radeval": str(radeval_version),
            "python_runtime": str(python_version),
        },
        "local_resource_setup": resource_info,
        "chexbert_protocol": {
            "source": "RadEval default protocol",
            "note": "uncertain/No Finding/binarization specifics are controlled by installed RadEval version",
        },
    }
    _write_json(outdir / "run_manifest.json", manifest)

    single_results: Dict[str, Any] = {}
    single_merged_metrics: Dict[str, Any] = {}
    single_available_keys: List[str] = []
    single_success_count = 0
    warnings: List[str] = []
    enabled_metric_names: List[str] = []
    if enable_chexbert:
        enabled_metric_names.append("chexbert")
    if enable_green:
        enabled_metric_names.append("green")
    if enable_radgraph:
        enabled_metric_names.append("radgraph")
    for metric_name in enabled_metric_names:
        _cleanup_cuda_memory()
        if metric_name == "green" and int(max(1, int(green_shards))) > 1:
            payload = _run_green_sharded(
                refs_eval,
                hyps_eval,
                green_shards=int(max(1, int(green_shards))),
                do_details=do_details,
                do_per_sample=do_per_sample,
            )
        elif metric_name == "radgraph" and int(max(1, int(radgraph_shards))) > 1:
            payload = _run_radgraph_sharded(
                refs_eval,
                hyps_eval,
                radgraph_shards=int(max(1, int(radgraph_shards))),
                do_details=do_details,
                do_per_sample=do_per_sample,
            )
        else:
            payload = _run_single_metric(
                metric_name,
                refs_eval,
                hyps_eval,
                do_details=do_details,
                do_per_sample=do_per_sample,
            )
        single_results[metric_name] = payload
        _write_json(outdir / f"{metric_name}_debug.json", payload)
        _cleanup_cuda_memory()
        if payload.get("success", False):
            single_success_count += 1
            part = _extract_summary(payload.get("result", {}) if isinstance(payload.get("result"), dict) else {})
            for k, v in dict(part.get("metrics", {}) or {}).items():
                single_merged_metrics[k] = v
            for k in list(part.get("available_keys", []) or []):
                if k not in single_available_keys:
                    single_available_keys.append(k)
        else:
            warnings.append(f"{metric_name} failed: {payload.get('error_message', 'unknown error')}")
    _write_json(outdir / "single_metric_overview.json", single_results)

    combined_payload: Dict[str, Any] = {
        "mode": "combined",
        "success": False,
        "result_keys": None,
        "result": None,
        "error_type": None,
        "error_message": None,
        "traceback": None,
    }
    combined_enable_green = bool(enable_green)
    combined_enable_radgraph = bool(enable_radgraph)
    if int(max(1, int(green_shards))) > 1 and combined_enable_green:
        combined_enable_green = False
        warnings.append("combined skipped GREEN because green_shards>1; merged GREEN is from sharded single metric.")
    if int(max(1, int(radgraph_shards))) > 1 and combined_enable_radgraph:
        combined_enable_radgraph = False
        warnings.append("combined skipped RadGraph because radgraph_shards>1; merged RadGraph is from sharded single metric.")
    if run_combined and enabled_metric_names:
        try:
            _ensure_local_metric_resources()
            from RadEval.RadEval import RadEval

            evaluator = RadEval(
                do_f1chexbert=bool(enable_chexbert),
                do_radgraph=bool(combined_enable_radgraph),
                do_green=bool(combined_enable_green),
                do_details=do_details,
                do_per_sample=do_per_sample,
            )
            results = evaluator(refs=refs_eval, hyps=hyps_eval)
            combined_payload["success"] = True
            combined_payload["result_keys"] = list(results.keys()) if isinstance(results, dict) else None
            combined_payload["result"] = results
        except Exception as exc:
            combined_payload["error_type"] = type(exc).__name__
            combined_payload["error_message"] = str(exc)
            combined_payload["traceback"] = traceback.format_exc()
            warnings.append(f"combined failed: {combined_payload['error_message']}")
    else:
        combined_payload["error_type"] = "Skipped"
        combined_payload["error_message"] = "combined execution disabled"

    _write_json(outdir / "combined_debug.json", combined_payload)
    combined_summary = _extract_summary(combined_payload.get("result", {}) if combined_payload.get("success") else {})
    combined_summary["success"] = bool(combined_payload.get("success", False))
    _write_json(outdir / "combined_summary.json", combined_summary)
    merged_metrics = dict(single_merged_metrics)
    for k, v in dict(combined_summary.get("metrics", {}) or {}).items():
        merged_metrics[k] = v
    merged_available_keys = list(single_available_keys)
    for k in list(combined_summary.get("available_keys", []) or []):
        if k not in merged_available_keys:
            merged_available_keys.append(k)
    overall_success = bool(combined_payload.get("success", False) or single_success_count > 0)

    return {
        "backend": "radeval",
        "success": overall_success,
        "num_samples": len(refs_eval),
        "metrics": merged_metrics,
        "available_keys": merged_available_keys,
        "warnings": warnings,
        "evaluation_config": {
            "text_mode": text_mode,
            "preprocessing_applied": [] if use_raw_text else ["strip_findings_impression_headers", "punctuation_spacing_cleanup"],
            "do_details": bool(do_details),
            "do_per_sample": bool(do_per_sample),
            "metrics_enabled": {
                "chexbert": bool(enable_chexbert),
                "radgraph": bool(enable_radgraph),
                "green": bool(enable_green),
            },
            "run_combined": bool(run_combined),
            "empty_ref_count": int(empty_ref_count),
            "empty_hyp_count": int(empty_hyp_count),
            "both_empty_count": int(both_empty_count),
            "radeval_version": str(radeval_version),
        },
        "artifacts": {
            "outdir": str(outdir),
            "input_csv": str(input_csv),
            "input_csv_raw": str(raw_input_csv),
            "input_csv_normalized": str(normalized_input_csv),
            "combined_summary": str(outdir / "combined_summary.json"),
            "combined_debug": str(outdir / "combined_debug.json"),
        },
    }
