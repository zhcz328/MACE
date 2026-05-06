from __future__ import annotations

import argparse
import json
import math
import shlex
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


def _has_flag(args: List[str], flag: str) -> bool:
    for tok in args:
        if tok == flag or tok.startswith(flag + "="):
            return True
    return False


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _split_cases_into_shards(lines: List[str], n_shards: int) -> List[List[str]]:
    if n_shards <= 1:
        return [lines]
    size = max(1, math.ceil(len(lines) / max(1, n_shards)))
    out: List[List[str]] = []
    for s in range(n_shards):
        chunk = lines[s * size : (s + 1) * size]
        if chunk:
            out.append(chunk)
    return out


def _parse_shards_schedule(text: str, rounds: int, default_shards: int) -> List[int]:
    raw = str(text or "").strip()
    if not raw:
        return [max(1, int(default_shards)) for _ in range(rounds)]
    vals: List[int] = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        vals.append(max(1, int(p)))
    if not vals:
        return [max(1, int(default_shards)) for _ in range(rounds)]
    if len(vals) >= rounds:
        return vals[:rounds]
    tail = vals[-1]
    return vals + [tail for _ in range(rounds - len(vals))]


def parse_args(argv: List[str] | None = None) -> Tuple[argparse.Namespace, List[str]]:
    p = argparse.ArgumentParser(
        description=(
            "Run multi-round MACE evolution with per-round parallel shards, then merge each round into one updated "
            "Clinical Codex via mace.cli.run_curator_updater_only."
        ),
        allow_abbrev=False,
    )
    p.add_argument("--seed-codex", "--seed-playbook", dest="seed_codex", required=True, help="Initial Clinical Codex used for round 1.")
    p.add_argument("--rounds", type=int, default=2, help="Number of rounds to run.")
    p.add_argument("--output-dir", required=True, help="Root output directory for all rounds.")
    p.add_argument("--round-prefix", default="round", help="Round folder prefix under --output-dir.")
    p.add_argument(
        "--updated-codex-name",
        "--updated-playbook-name",
        dest="updated_codex_name",
        default="codex_updated.json",
        help="Filename for the per-round updated Clinical Codex inside the merged round folder.",
    )
    p.add_argument(
        "--python-exe",
        default=sys.executable,
        help="Python executable used to launch sub-commands.",
    )
    p.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue later rounds when one round fails (default: stop on first failure).",
    )
    p.add_argument(
        "--cases-per-round",
        type=int,
        default=20,
        help="Slice cases sequentially per round with this window size.",
    )
    p.add_argument(
        "--cases-start-index",
        type=int,
        default=0,
        help="Start index (0-based) for case slicing.",
    )
    p.add_argument(
        "--shards-per-round",
        type=int,
        default=2,
        help="Parallel shard count per round when --shards-schedule is not set.",
    )
    p.add_argument(
        "--shards-schedule",
        default="",
        help="Optional comma-separated per-round shard counts, e.g. '2,3,2'.",
    )
    args, passthrough = p.parse_known_args(argv)
    return args, passthrough


def main() -> None:
    args, passthrough = parse_args()

    rounds = max(1, int(args.rounds))
    root_dir = Path(expand_cli_path(args.output_dir))
    root_dir.mkdir(parents=True, exist_ok=True)
    shard_plan = _parse_shards_schedule(args.shards_schedule, rounds, args.shards_per_round)

    # run_prompt_chain passthrough clean-up.
    overridden_prompt = [
        "--codex",
        "--output-dir",
        "--write-updated-codex",
        "--cases",
        "--max-cases",
        "--emit-codex-update-plan",
    ]
    base_passthrough = _strip_overridden_flags(list(passthrough), overridden_prompt)
    cases_arg = _extract_flag_value(list(passthrough), "--cases")
    max_cases_arg = _extract_flag_value(list(passthrough), "--max-cases")
    if not cases_arg:
        raise ValueError("Please pass --cases in passthrough args for run_prompt_chain.")
    rule_bank_arg = _extract_flag_value(list(passthrough), "--rule-bank")
    if not rule_bank_arg:
        raise ValueError("Please pass --rule-bank in passthrough args for run_prompt_chain.")

    cases_path = Path(expand_cli_path(cases_arg))
    if not cases_path.exists():
        raise FileNotFoundError(f"Cases file not found: {cases_path}")

    all_case_lines = [x for x in cases_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if str(max_cases_arg).strip():
        try:
            mx = int(str(max_cases_arg).strip())
            if mx > 0:
                all_case_lines = all_case_lines[:mx]
        except Exception:
            pass
    start_idx = max(0, int(args.cases_start_index))
    if start_idx > 0:
        all_case_lines = all_case_lines[start_idx:]
    per_round = max(1, int(args.cases_per_round))

    started_at = utc_now_iso()
    started_ts = time.time()
    seed_codex = Path(expand_cli_path(args.seed_codex))
    current_codex = seed_codex
    round_rows: List[Dict[str, Any]] = []

    for ridx in range(1, rounds + 1):
        round_name = f"{args.round_prefix}_{ridx:02d}"
        round_dir = root_dir / round_name
        round_dir.mkdir(parents=True, exist_ok=True)
        merged_dir = round_dir / "merged"
        merged_dir.mkdir(parents=True, exist_ok=True)
        round_codex_out = merged_dir / str(args.updated_codex_name)
        n_shards = max(1, int(shard_plan[ridx - 1]))
        codex_in = current_codex

        start = (ridx - 1) * per_round
        end = start + per_round
        chunk = all_case_lines[start:end]
        if not chunk:
            print(f"[MACE-MULTIROUND-PARALLEL] round={ridx} no remaining cases, stop.")
            break

        shard_chunks = _split_cases_into_shards(chunk, n_shards)
        shard_rows: List[Dict[str, Any]] = []
        shard_procs: List[Tuple[int, subprocess.Popen[Any], List[str], Path, Path]] = []
        reflection_paths: List[Path] = []

        print(
            f"[MACE-MULTIROUND-PARALLEL] round={ridx}/{rounds} "
            f"codex_in={codex_in} cases={len(chunk)} shards={len(shard_chunks)}"
        )
        r_started = utc_now_iso()
        r_started_ts = time.time()

        for sidx, shard_lines in enumerate(shard_chunks, start=1):
            shard_id = f"shard_{sidx:02d}"
            shard_dir = round_dir / shard_id
            shard_dir.mkdir(parents=True, exist_ok=True)
            shard_cases_path = shard_dir / "cases.jsonl"
            shard_cases_path.write_text("\n".join(shard_lines) + "\n", encoding="utf-8")

            cmd = [
                str(args.python_exe),
                "-m",
                "mace.cli.run_prompt_chain",
                "--codex",
                str(codex_in),
                "--output-dir",
                str(shard_dir),
                "--cases",
                str(shard_cases_path),
                "--max-cases",
                "0",
            ] + list(base_passthrough)
            print(f"[MACE-MULTIROUND-PARALLEL] round={ridx} {shard_id} cmd={shlex.join(cmd)}")
            proc = subprocess.Popen(cmd)
            refl_path = shard_dir / "reflection_outputs.jsonl"
            reflection_paths.append(refl_path)
            shard_procs.append((sidx, proc, cmd, shard_dir, refl_path))

        shard_failed = False
        for sidx, proc, cmd, shard_dir, refl_path in shard_procs:
            rc = int(proc.wait())
            shard_rows.append(
                {
                    "shard_index": sidx,
                    "returncode": rc,
                    "output_dir": str(shard_dir),
                    "cases_path": str(shard_dir / "cases.jsonl"),
                    "reflection_path": str(refl_path),
                    "cmd": shlex.join(cmd),
                }
            )
            if rc != 0:
                shard_failed = True

        merge_rc = -1
        merge_cmd: List[str] = []
        merge_score: Dict[str, Any] = {}
        if not shard_failed:
            existing_reflections = [str(p) for p in reflection_paths if p.exists()]
            if not existing_reflections:
                shard_failed = True
            else:
                merge_cmd = [
                    str(args.python_exe),
                    "-m",
                    "mace.cli.run_curator_updater_only",
                    "--codex",
                    str(codex_in),
                    "--rule-bank",
                    str(rule_bank_arg),
                    "--cases",
                    str(cases_path),
                    "--reflection-MIMIC-CXR",
                ] + existing_reflections + [
                    "--output-dir",
                    str(merged_dir),
                    "--write-updated-codex",
                    str(round_codex_out),
                ]

                # Forward shared knobs from passthrough when present.
                for flag in (
                    "--api-base",
                    "--api-key",
                    "--generator-model",
                    "--curator-model",
                    "--curator-mode",
                    "--timeout",
                    "--retries",
                    "--temperature",
                    "--max-tokens-generator",
                    "--max-tokens-curator",
                    "--validation-max-cases",
                    "--validation-stage1-cases",
                    "--validation-max-candidates",
                    "--validation-min-gain-chexbert-all",
                    "--validation-min-gain-radgraph",
                    "--validation-min-gain-green",
                    "--max-active-rules",
                    "--max-new-active-rules-per-round",
                ):
                    v = _extract_flag_value(list(passthrough), flag)
                    if str(v).strip():
                        merge_cmd.extend([flag, str(v)])

                # Backward compatibility: old threshold flags.
                b4 = _extract_flag_value(list(passthrough), "--validation-min-gain-b4")
                rl = _extract_flag_value(list(passthrough), "--validation-min-gain-rl")
                mtr = _extract_flag_value(list(passthrough), "--validation-min-gain-mtr")
                if str(b4).strip() and not _extract_flag_value(list(passthrough), "--validation-min-gain-chexbert-all"):
                    merge_cmd.extend(["--validation-min-gain-chexbert-all", str(b4)])
                if str(rl).strip() and not _extract_flag_value(list(passthrough), "--validation-min-gain-radgraph"):
                    merge_cmd.extend(["--validation-min-gain-radgraph", str(rl)])
                if str(mtr).strip() and not _extract_flag_value(list(passthrough), "--validation-min-gain-green"):
                    merge_cmd.extend(["--validation-min-gain-green", str(mtr)])

                for bool_flag in (
                    "--include-rule-bank-shadow",
                    "--include-rule-bank-deprecated",
                    "--allow-shadow-promotion",
                    "--validation-allow-flat",
                ):
                    if _has_flag(list(passthrough), bool_flag):
                        merge_cmd.append(bool_flag)

                print(f"[MACE-MULTIROUND-PARALLEL] round={ridx} merge cmd={shlex.join(merge_cmd)}")
                merge_rc = int(subprocess.run(merge_cmd).returncode)
                merge_score = _load_json(merged_dir / "summary.json")
                if merge_rc == 0 and round_codex_out.exists():
                    current_codex = round_codex_out

        r_finished = utc_now_iso()
        r_elapsed = max(0.0, time.time() - r_started_ts)
        round_ok = (not shard_failed) and merge_rc == 0 and round_codex_out.exists()

        row = {
            "round_index": ridx,
            "round_name": round_name,
            "started_at": r_started,
            "finished_at": r_finished,
            "duration_seconds": round(r_elapsed, 3),
            "codex_in": str(codex_in),
            "codex_out": str(round_codex_out),
            "output_dir": str(round_dir),
            "merged_dir": str(merged_dir),
            "round_case_count": len(chunk),
            "round_shards": len(shard_chunks),
            "shards": shard_rows,
            "merge_returncode": int(merge_rc),
            "merge_cmd": shlex.join(merge_cmd) if merge_cmd else "",
            "merge_summary": merge_score,
            "success": bool(round_ok),
        }
        round_rows.append(row)

        if not round_ok:
            print(f"[MACE-MULTIROUND-PARALLEL][ERROR] round={ridx} failed")
            if not args.continue_on_error:
                break

    finished_at = utc_now_iso()
    elapsed = max(0.0, time.time() - started_ts)
    summary_obj = {
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_seconds": round(elapsed, 3),
        "rounds_requested": rounds,
        "rounds_completed": len([x for x in round_rows if bool(x.get("success", False))]),
        "seed_codex": str(seed_codex),
        "final_codex": str(current_codex),
        "output_dir": str(root_dir),
        "round_prefix": str(args.round_prefix),
        "updated_codex_name": str(args.updated_codex_name),
        "cases_per_round": int(per_round),
        "cases_start_index": int(start_idx),
        "shards_per_round_default": int(args.shards_per_round),
        "shards_schedule": shard_plan,
        "rounds": round_rows,
    }
    write_json(root_dir / "multiround_parallel_summary.json", summary_obj)
    print(
        "[MACE-MULTIROUND-PARALLEL] completed "
        f"rounds_ok={summary_obj['rounds_completed']} summary={root_dir / 'multiround_parallel_summary.json'}"
    )


if __name__ == "__main__":
    main()






