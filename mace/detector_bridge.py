from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

from mace.utils import expand_cli_path


def _write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    if payload:
        payload += "\n"
    path.write_text(payload, encoding="utf-8")


def ensure_detector_output_jsonl(
    *,
    use_anatomy_proposer: bool,
    detector_output_jsonl: str,
    detector_checkpoint: str,
    detector_input: str,
    cases_rows: List[Dict],
    output_dir: Path,
    batch_size: int = 8,
    score_threshold: float = 0.10,
    force_regenerate: bool = False,
) -> str:
    """
    Return detector output jsonl path.
    If detector_output_jsonl is empty and anatomy proposer is enabled,
    run detector inference once and generate it automatically.
    """
    if not use_anatomy_proposer:
        return str(expand_cli_path(detector_output_jsonl or ""))

    det_jsonl = str(expand_cli_path(detector_output_jsonl or "")).strip()
    if det_jsonl and (not bool(force_regenerate)):
        return det_jsonl

    ckpt = str(expand_cli_path(detector_checkpoint or "")).strip()
    inp = str(expand_cli_path(detector_input or "")).strip()
    if not ckpt:
        raise ValueError(
            "--use-anatomy-proposer enabled but no --detector-output-jsonl provided; "
            "please provide --detector-checkpoint for auto detector run."
        )
    if not inp:
        raise ValueError(
            "--use-anatomy-proposer enabled but no --detector-output-jsonl provided; "
            "please provide --detector-input for auto detector run."
        )

    if not cases_rows:
        raise ValueError("Cannot auto-run detector: empty cases rows.")

    auto_dir = output_dir / "_auto_detector"
    auto_dir.mkdir(parents=True, exist_ok=True)
    cases_jsonl = auto_dir / "cases_for_detector.jsonl"
    out_jsonl = auto_dir / "detector_outputs.jsonl"
    cache_dir = auto_dir / "cache"
    _write_jsonl(cases_jsonl, cases_rows)

    script = Path(__file__).resolve().parents[1] / "run_detector_only.py"
    if not script.exists():
        raise FileNotFoundError(f"Auto detector script not found: {script}")

    max_images = max(1, len(cases_rows))
    cmd = [
        sys.executable,
        str(script),
        "--checkpoint",
        ckpt,
        "--input",
        inp,
        "--max-images",
        str(max_images),
        "--batch-size",
        str(max(1, int(batch_size))),
        "--score-threshold",
        str(float(score_threshold)),
        "--output-dir",
        str(cache_dir),
        "--detector-jsonl-out",
        str(out_jsonl),
        "--cases-jsonl",
        str(cases_jsonl),
        "--only-cases-jsonl",
    ]
    if Path(inp).is_dir():
        cmd.append("--recursive")

    print("[MACE][AUTO-DETECTOR] Generating detector_output_jsonl ...")
    print(f"[MACE][AUTO-DETECTOR] cmd={' '.join(cmd)}")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Auto detector run failed with return code={proc.returncode}. "
            f"Please run run_detector_only.py manually and pass --detector-output-jsonl."
        )
    if not out_jsonl.exists():
        raise RuntimeError(f"Auto detector finished but output not found: {out_jsonl}")
    print(f"[MACE][AUTO-DETECTOR] detector_output_jsonl={out_jsonl}")
    return str(out_jsonl)


