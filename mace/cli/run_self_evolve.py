from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List


def _fmt_seconds(seconds: float) -> str:
    sec = max(0, int(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, description="Run the multi-round MACE self-evolution loop.")
    p.add_argument("--initial-codex", "--initial-playbook", dest="initial_codex", required=True, help="Initial Clinical Codex path for round 0.")
    p.add_argument("--rule-bank", required=True, help="Rule bank path for EDA rule matching.")
    p.add_argument("--cases", required=True, help="Cases jsonl path.")
    p.add_argument("--output-root", required=True, help="Root output directory for all rounds.")
    p.add_argument("--rounds", type=int, default=3, help="Number of rounds to run.")
    p.add_argument("--max-cases", type=int, default=0, help="Optional cap of cases per round.")
    p.add_argument("--api-base", default="", help="Shared API base URL for API-backed modes.")
    p.add_argument("--generator-mode", choices=["api", "heuristic"], default="api")
    p.add_argument("--fail-on-generator-error", action="store_true")
    p.add_argument("--api-key", default="")
    p.add_argument("--generator-model", default="gpt-4o-mini")
    p.add_argument("--reflector-model", default="gpt-4o-mini")
    p.add_argument("--curator-model", default="gpt-4o-mini")
    p.add_argument("--reflector-mode", choices=["rule", "api"], default="api")
    p.add_argument("--curator-mode", choices=["rule", "api"], default="api")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens-generator", type=int, default=1200)
    p.add_argument("--max-tokens-reflector", type=int, default=2400)
    p.add_argument("--max-tokens-curator", type=int, default=3200)
    p.add_argument("--include-shadow-rules", action="store_true")
    p.add_argument("--include-rule-bank-shadow", action="store_true")
    p.add_argument("--include-rule-bank-deprecated", action="store_true")
    p.add_argument("--allow-shadow-promotion", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    current_codex = Path(args.initial_codex)
    rounds_summary: List[dict] = []
    total_start = time.time()
    print(f"[MACE-SELF-EVOLVE] Starting {args.rounds} rounds...")

    for ridx in range(args.rounds):
        round_dir = output_root / f"round_{ridx:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        next_codex = round_dir / "next_codex.json"

        cmd = [
            sys.executable,
            "-m",
            "mace.cli.run_prompt_chain",
            "--codex",
            str(current_codex),
            "--rule-bank",
            str(args.rule_bank),
            "--cases",
            str(args.cases),
            "--output-dir",
            str(round_dir),
            "--generator-mode",
            str(args.generator_mode),
            "--api-base",
            str(args.api_base),
            "--api-key",
            str(args.api_key),
            "--generator-model",
            str(args.generator_model),
            "--reflector-model",
            str(args.reflector_model),
            "--curator-model",
            str(args.curator_model),
            "--reflector-mode",
            str(args.reflector_mode),
            "--curator-mode",
            str(args.curator_mode),
            "--timeout",
            str(args.timeout),
            "--retries",
            str(args.retries),
            "--temperature",
            str(args.temperature),
            "--max-tokens-generator",
            str(args.max_tokens_generator),
            "--max-tokens-reflector",
            str(args.max_tokens_reflector),
            "--max-tokens-curator",
            str(args.max_tokens_curator),
            "--emit-codex-update-plan",
            "--write-updated-codex",
            str(next_codex),
        ]
        if args.fail_on_generator_error:
            cmd.append("--fail-on-generator-error")
        if args.max_cases and args.max_cases > 0:
            cmd.extend(["--max-cases", str(args.max_cases)])
        if args.include_shadow_rules:
            cmd.append("--include-shadow-rules")
        if args.include_rule_bank_shadow:
            cmd.append("--include-rule-bank-shadow")
        if args.include_rule_bank_deprecated:
            cmd.append("--include-rule-bank-deprecated")
        if args.allow_shadow_promotion:
            cmd.append("--allow-shadow-promotion")

        round_start = time.time()
        print(f"[MACE-SELF-EVOLVE][ROUND] {ridx + 1}/{args.rounds} running...")
        proc = subprocess.run(cmd)
        elapsed = time.time() - round_start
        total_elapsed = time.time() - total_start
        completed = ridx + 1
        avg_round = total_elapsed / completed
        remain = max(0, args.rounds - completed)
        eta = avg_round * remain
        rounds_summary.append(
            {
                "round": ridx,
                "input_codex": str(current_codex),
                "output_dir": str(round_dir),
                "next_codex": str(next_codex),
                "return_code": int(proc.returncode),
                "duration_seconds": round(elapsed, 3),
            }
        )
        print(
            f"[MACE-SELF-EVOLVE][PROGRESS] {completed}/{args.rounds} "
            f"round_elapsed={_fmt_seconds(elapsed)} total_elapsed={_fmt_seconds(total_elapsed)} "
            f"eta={_fmt_seconds(eta)} rc={proc.returncode}"
        )
        if proc.returncode != 0:
            break
        current_codex = next_codex

    result = {
        "rounds_requested": int(args.rounds),
        "rounds_completed": len([r for r in rounds_summary if r["return_code"] == 0]),
        "had_failures": bool(any(int(r.get("return_code", 1)) != 0 for r in rounds_summary)),
        "final_codex": str(current_codex),
        "total_duration_seconds": round(time.time() - total_start, 3),
        "rounds": rounds_summary,
    }
    (output_root / "self_evolve_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[MACE-SELF-EVOLVE] Summary: {output_root / 'self_evolve_summary.json'}")
    if bool(result["had_failures"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()






