from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from mace.schema import utc_now_iso
from mace.utils import expand_cli_path, write_json


def _strip_overridden_flags(args: List[str], flags: List[str]) -> List[str]:
    out: List[str] = []
    i = 0
    flag_set = set(flags)
    while i < len(args):
        tok = args[i]
        key = tok.split("=", 1)[0] if tok.startswith("--") else tok
        if key in flag_set:
            if "=" in tok:
                i += 1
                continue
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                i += 2
            else:
                i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _extract_flag_value(args: List[str], flag: str) -> str:
    for i, tok in enumerate(args):
        if tok == flag:
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                return args[i + 1]
            return ""
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return ""


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def parse_args(argv: List[str] | None = None) -> Tuple[argparse.Namespace, List[str]]:
    p = argparse.ArgumentParser(
        description="Run multi-round MACE evolution by chaining updated Clinical Codex snapshots across rounds.",
        allow_abbrev=False,
    )
    p.add_argument("--seed-codex", "--seed-playbook", dest="seed_codex", required=True, help="Initial Clinical Codex used for round 1.")
    p.add_argument("--rounds", type=int, default=4, help="Number of rounds to run.")
    p.add_argument("--output-dir", required=True, help="Root output directory for all rounds.")
    p.add_argument("--round-prefix", default="round", help="Round folder prefix under --output-dir.")
    p.add_argument(
        "--updated-codex-name",
        "--updated-playbook-name",
        dest="updated_codex_name",
        default="codex_updated.json",
        help="Filename for the per-round updated Clinical Codex inside each round folder.",
    )
    p.add_argument(
        "--python-exe",
        default=sys.executable,
        help="Python executable used to launch single-round run_prompt_chain.",
    )
    p.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue later rounds when one round fails (default: stop on first failure).",
    )
    p.add_argument(
        "--cases-per-round",
        type=int,
        default=0,
        help="If >0, slice cases sequentially per round with this window size.",
    )
    p.add_argument(
        "--cases-start-index",
        type=int,
        default=0,
        help="Start index (0-based) for case slicing when --cases-per-round > 0.",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Worker count forwarded to run_prompt_chain for per-case parallelism.",
    )
    p.add_argument(
        "--score-green-shards",
        type=int,
        default=1,
        help="Shard count forwarded to run_prompt_chain GREEN scoring.",
    )
    p.add_argument(
        "--score-radgraph-shards",
        type=int,
        default=1,
        help="Shard count forwarded to run_prompt_chain RadGraph scoring.",
    )
    args, passthrough = p.parse_known_args(argv)
    return args, passthrough


def main() -> None:
    args, passthrough = parse_args()

    rounds = max(1, int(args.rounds))
    root_dir = Path(expand_cli_path(args.output_dir))
    root_dir.mkdir(parents=True, exist_ok=True)

    overridden = ["--codex", "--output-dir", "--write-updated-codex"]
    clean_passthrough = _strip_overridden_flags(list(passthrough), overridden)
    cases_per_round = max(0, int(args.cases_per_round))
    cases_start_index = max(0, int(args.cases_start_index))
    cases_arg = _extract_flag_value(clean_passthrough, "--cases")
    max_cases_arg = _extract_flag_value(clean_passthrough, "--max-cases")
    shared_rule_state_path_arg = _extract_flag_value(clean_passthrough, "--rule-state-path")
    shared_rule_state_path = Path(expand_cli_path(shared_rule_state_path_arg)) if shared_rule_state_path_arg else None

    all_case_lines: List[str] = []
    if cases_per_round > 0:
        if not cases_arg:
            raise ValueError("--cases-per-round requires passing --cases in passthrough args.")
        cases_path = Path(expand_cli_path(cases_arg))
        if not cases_path.exists():
            raise FileNotFoundError(f"Cases file not found: {cases_path}")
        all_case_lines = cases_path.read_text(encoding="utf-8").splitlines()
        if str(max_cases_arg).strip():
            try:
                mx = int(str(max_cases_arg).strip())
                if mx > 0:
                    all_case_lines = all_case_lines[:mx]
            except Exception:
                pass
        if cases_start_index > 0:
            all_case_lines = all_case_lines[cases_start_index:]

    base_passthrough = clean_passthrough
    if not _extract_flag_value(base_passthrough, "--num-workers"):
        base_passthrough = list(base_passthrough) + ["--num-workers", str(max(1, int(args.num_workers)))]
    if not _extract_flag_value(base_passthrough, "--score-green-shards"):
        base_passthrough = list(base_passthrough) + ["--score-green-shards", str(max(1, int(args.score_green_shards)))]
    if not _extract_flag_value(base_passthrough, "--score-radgraph-shards"):
        base_passthrough = list(base_passthrough) + [
            "--score-radgraph-shards",
            str(max(1, int(args.score_radgraph_shards))),
        ]
    if cases_per_round > 0:
        base_passthrough = _strip_overridden_flags(base_passthrough, ["--cases", "--max-cases"])

    started_at = utc_now_iso()
    started_ts = time.time()
    seed_codex = Path(expand_cli_path(args.seed_codex))
    current_codex = seed_codex
    round_rows: List[Dict[str, Any]] = []
    failed_rounds: List[int] = []

    for ridx in range(1, rounds + 1):
        round_name = f"{args.round_prefix}_{ridx:02d}"
        round_dir = root_dir / round_name
        round_dir.mkdir(parents=True, exist_ok=True)
        round_codex_out = round_dir / str(args.updated_codex_name)

        round_passthrough = list(base_passthrough)
        round_cases_path = ""
        round_case_count = 0
        if cases_per_round > 0:
            start = (ridx - 1) * cases_per_round
            end = start + cases_per_round
            chunk = all_case_lines[start:end]
            if not chunk:
                print(f"[MACE-MULTIROUND] round={ridx} has no remaining cases, stop.")
                break
            round_case_count = len(chunk)
            round_cases_file = round_dir / "cases_round.jsonl"
            round_cases_file.write_text("\n".join(chunk) + "\n", encoding="utf-8")
            round_cases_path = str(round_cases_file)
            round_passthrough.extend(["--cases", round_cases_path, "--max-cases", "0"])

        cmd: List[str] = [
            str(args.python_exe),
            "-m",
            "mace.cli.run_prompt_chain",
            "--codex",
            str(current_codex),
            "--output-dir",
            str(round_dir),
            "--write-updated-codex",
            str(round_codex_out),
        ] + round_passthrough

        print(f"[MACE-MULTIROUND] round={ridx}/{rounds} codex_in={current_codex}")
        print(f"[MACE-MULTIROUND] cmd={shlex.join(cmd)}")
        r_started = utc_now_iso()
        r_started_ts = time.time()
        proc = subprocess.run(cmd)
        r_finished = utc_now_iso()
        r_elapsed = max(0.0, time.time() - r_started_ts)

        summary = _load_json(round_dir / "summary.json")
        plan = _load_json(round_dir / "codex_update_plan.json")
        score = _load_json(round_dir / "score.json")
        round_rule_state_snapshot = ""
        if shared_rule_state_path is not None and shared_rule_state_path.exists():
            snap_path = round_dir / "shadow_rule_state_snapshot.json"
            try:
                shutil.copy2(shared_rule_state_path, snap_path)
                round_rule_state_snapshot = str(snap_path)
            except Exception as exc:
                print(
                    f"[MACE-MULTIROUND][WARN] round={ridx} failed to copy rule-state snapshot "
                    f"from {shared_rule_state_path} to {snap_path}: {exc}"
                )

        row = {
            "round_index": ridx,
            "round_name": round_name,
            "returncode": int(proc.returncode),
            "started_at": r_started,
            "finished_at": r_finished,
            "duration_seconds": round(r_elapsed, 3),
            "codex_in": str(current_codex),
            "codex_out": str(round_codex_out),
            "output_dir": str(round_dir),
            "summary_path": str(round_dir / "summary.json"),
            "curator_output_path": str(round_dir / "curator_output.json"),
            "codex_update_plan_path": str(round_dir / "codex_update_plan.json"),
            "generation_outputs_path": str(round_dir / "generation_outputs.jsonl"),
            "score_path": str(round_dir / "score.json"),
            "rule_state_snapshot_path": round_rule_state_snapshot,
            "summary_metrics": {
                "num_cases": int(summary.get("num_cases", 0) or 0),
                "num_missing_rule_topics": int(summary.get("num_missing_rule_topics", 0) or 0),
                "num_unique_missing_rule_topics": int(summary.get("num_unique_missing_rule_topics", 0) or 0),
            },
            "score_summary": {
                "success": bool(score.get("success", False)),
                "metrics": dict(score.get("metrics", {}) or {}) if isinstance(score.get("metrics", {}), dict) else {},
            },
            "cases_slice": {
                "cases_per_round": cases_per_round,
                "cases_start_index": cases_start_index,
                "round_cases_path": round_cases_path,
                "round_case_count": round_case_count,
            },
            "candidate_counts": {
                "existing": len(plan.get("candidate_existing_rule_ids", []) or []),
                "shadow": len(plan.get("candidate_shadow_rule_ids", []) or []),
                "evidence_usage": len(plan.get("candidate_evidence_usage_rule_ids", []) or []),
                "novel_total": len(plan.get("candidate_novel_rule_ids", []) or []),
            },
            "accepted_counts": {
                "existing": len(plan.get("accepted_existing_rule_ids", []) or []),
                "shadow": len(plan.get("accepted_shadow_rule_ids", []) or []),
                "evidence_usage": len(plan.get("accepted_evidence_usage_rule_ids", []) or []),
                "novel_total": len(plan.get("accepted_novel_rule_ids", []) or []),
            },
            "accepted_rule_ids": {
                "existing": list(plan.get("accepted_existing_rule_ids", []) or []),
                "shadow": list(plan.get("accepted_shadow_rule_ids", []) or []),
                "evidence_usage": list(plan.get("accepted_evidence_usage_rule_ids", []) or []),
                "novel_total": list(plan.get("accepted_novel_rule_ids", []) or []),
            },
            "demoted_by_promotion_cap": list(plan.get("demoted_by_promotion_cap", []) or []),
        }
        round_rows.append(row)

        if proc.returncode != 0:
            failed_rounds.append(ridx)
            print(f"[MACE-MULTIROUND][ERROR] round={ridx} failed, returncode={proc.returncode}")
            if not args.continue_on_error:
                break
            if round_codex_out.exists():
                current_codex = round_codex_out
            continue

        if round_codex_out.exists():
            current_codex = round_codex_out
        else:
            print(f"[MACE-MULTIROUND][WARN] round={ridx} missing updated codex: {round_codex_out}")
            if not args.continue_on_error:
                break

    finished_at = utc_now_iso()
    elapsed = max(0.0, time.time() - started_ts)
    summary_obj = {
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_seconds": round(elapsed, 3),
        "rounds_requested": rounds,
        "rounds_attempted": len(round_rows),
        "rounds_completed": sum(1 for row in round_rows if int(row.get("returncode", 1)) == 0),
        "round_failures": list(failed_rounds),
        "had_failures": bool(failed_rounds),
        "seed_codex": str(seed_codex),
        "final_codex": str(current_codex),
        "output_dir": str(root_dir),
        "round_prefix": str(args.round_prefix),
        "updated_codex_name": str(args.updated_codex_name),
        "cases_per_round": int(cases_per_round),
        "cases_start_index": int(cases_start_index),
        "rounds": round_rows,
    }
    write_json(root_dir / "multiround_summary.json", summary_obj)
    print(
        f"[MACE-MULTIROUND] completed={summary_obj['rounds_completed']} attempted={summary_obj['rounds_attempted']} "
        f"failures={len(failed_rounds)} summary={root_dir / 'multiround_summary.json'}"
    )
    if failed_rounds and not bool(args.continue_on_error):
        raise SystemExit(1)


if __name__ == "__main__":
    main()







