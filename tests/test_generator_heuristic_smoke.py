from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_generator_heuristic_smoke(tmp_path: Path) -> None:
    output_path = tmp_path / "generation_outputs.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mace.cli.run_generator_only",
            "--cases",
            "mace/data/cases_demo.jsonl",
            "--output",
            str(output_path),
            "--run-all",
            "--mode",
            "heuristic",
            "--max-cases",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert output_path.exists()
    lines = [line for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["case_id"] == "demo_0001"
    assert isinstance(row.get("pred_report", ""), str)
    assert row.get("pred_report", "").strip()
