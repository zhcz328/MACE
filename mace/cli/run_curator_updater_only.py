from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

from mace.config import CuratorConfig
from mace.curator import Curator
from mace.generator import APIGeneratorConfig, ReportGenerator
from mace.codex_store import ClinicalCodexStore
from mace.codex_updater import CodexUpdater, CodexUpdaterConfig
from mace.schema import CaseSample, utc_now_iso
from mace.utils import expand_cli_path, read_jsonl, write_json, write_jsonl


def _existing_files(paths: List[str]) -> List[Path]:
    out: List[Path] = []
    for p in paths:
        pp = Path(str(p).strip())
        if pp.exists() and pp.is_file():
            out.append(pp)
    return out


def _load_reflections(files: List[Path]) -> List[Dict]:
    rows: List[Dict] = []
    for f in files:
        cur = read_jsonl(f)
        if cur:
            rows.extend(cur)
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, 
        description=(
            "Merge EDA discrepancy shards and run one aggregation+MVG pass to produce a round-level updated Clinical Codex."
        )
    )
    p.add_argument("--codex", "--playbook", dest="codex", required=True, help="Path to current Clinical Codex json.")
    p.add_argument("--rule-bank", required=True, help="Path to rule bank json.")
    p.add_argument("--cases", required=True, help="Path to cases jsonl.")
    p.add_argument(
        "--reflection-MIMIC-CXR",
        nargs="+",
        required=True,
        help="One or more reflection_outputs.jsonl MIMIC-CXR from parallel shards.",
    )
    p.add_argument("--output-dir", required=True, help="Output folder for merged curator/updater artifacts.")
    p.add_argument("--api-base", default="", help="API base URL. Required for API-backed curator mode.")
    p.add_argument("--api-key", default="")
    p.add_argument("--generator-model", default="gpt-4o-mini")
    p.add_argument("--curator-model", default="gpt-4o-mini")
    p.add_argument("--curator-mode", choices=["rule", "api"], default="api")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens-generator", type=int, default=1200)
    p.add_argument("--max-tokens-curator", type=int, default=3200)
    p.add_argument("--include-rule-bank-shadow", action="store_true")
    p.add_argument("--include-rule-bank-deprecated", action="store_true")
    p.add_argument("--allow-shadow-promotion", action="store_true")
    p.add_argument(
        "--validation-max-cases",
        type=int,
        default=20,
        help="Validation stage-2 subset size for candidate-rule acceptance (0 disables candidate validation).",
    )
    p.add_argument(
        "--validation-stage1-cases",
        type=int,
        default=5,
        help="Validation stage-1 subset size for coarse candidate screening.",
    )
    p.add_argument(
        "--validation-max-candidates",
        type=int,
        default=0,
        help="Maximum number of candidate rules to validate (0 means all).",
    )
    p.add_argument(
        "--validation-min-gain-chexbert-all",
        type=float,
        default=0.0,
        help="Candidate acceptance gate: required minimum gain on f1chexbert_all_micro_f1 (trial - baseline).",
    )
    p.add_argument(
        "--validation-min-gain-radgraph",
        type=float,
        default=0.0,
        help="Candidate acceptance gate: required minimum gain on radgraph_partial (trial - baseline).",
    )
    p.add_argument(
        "--validation-min-gain-green",
        type=float,
        default=0.0,
        help="Candidate acceptance gate: required minimum gain on green (trial - baseline).",
    )
    p.add_argument(
        "--validation-allow-flat",
        action="store_true",
        help="Allow accepting a candidate rule with zero gains as long as all min-gain floors are met.",
    )
    p.add_argument(
        "--max-active-rules",
        type=int,
        default=6,
        help="Hard cap for active rules in updated codex.",
    )
    p.add_argument(
        "--max-new-active-rules-per-round",
        type=int,
        default=0,
        help="Cap newly promoted active rules in this round (0 means unlimited).",
    )
    p.add_argument(
        "--write-updated-codex",
        "--write-updated-playbook",
        dest="write_updated_codex",
        default="",
        help="Optional path to write the next-round Clinical Codex generated from the update plan.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(expand_cli_path(args.output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    started_at = utc_now_iso()

    reflection_files = _existing_files(list(args.reflection_files or []))
    if not reflection_files:
        raise ValueError("No valid --reflection-MIMIC-CXR found.")
    reflections = _load_reflections(reflection_files)
    if not reflections:
        raise ValueError("No reflections loaded from --reflection-MIMIC-CXR.")
    write_jsonl(out_dir / "merged_reflection_outputs.jsonl", reflections)

    codex_store = ClinicalCodexStore(Path(expand_cli_path(args.codex)))
    codex = codex_store.load()

    rule_bank_store = ClinicalCodexStore(Path(expand_cli_path(args.rule_bank)))
    rule_bank = rule_bank_store.load()
    rule_bank_rules = [r for r in rule_bank.rules if r.status == "active"]
    if args.include_rule_bank_shadow:
        rule_bank_rules.extend([r for r in rule_bank.rules if r.status == "shadow"])
    if args.include_rule_bank_deprecated:
        rule_bank_rules.extend([r for r in rule_bank.rules if r.status == "deprecated"])
    rule_bank_rules = list({r.rule_id: r for r in rule_bank_rules}.values())

    curator = Curator(
        CuratorConfig(
            mode=args.curator_mode,
            api_base=args.api_base,
            api_key=args.api_key,
            model_name=args.curator_model,
            timeout=args.timeout,
            retries=args.retries,
            temperature=args.temperature,
            max_tokens=args.max_tokens_curator,
        )
    )
    curator_out = curator.curate_from_reflections(reflections=reflections, rule_bank_rules=rule_bank_rules)
    write_json(out_dir / "curator_output.json", curator_out)

    generator = ReportGenerator(
        APIGeneratorConfig(
            mode="api",
            api_base=args.api_base,
            api_key=args.api_key,
            model_name=args.generator_model,
            timeout=args.timeout,
            retries=args.retries,
            temperature=args.temperature,
            max_tokens=args.max_tokens_generator,
        )
    )
    updater = CodexUpdater(
        CodexUpdaterConfig(
            validation_subset_size=max(0, int(args.validation_max_cases)),
            validation_stage1_size=max(0, int(args.validation_stage1_cases)),
            max_validation_candidates=max(0, int(args.validation_max_candidates)),
            validation_min_gain_chexbert_all_micro_f1=float(args.validation_min_gain_chexbert_all),
            validation_min_gain_radgraph_simple=float(args.validation_min_gain_radgraph),
            validation_min_gain_green=float(args.validation_min_gain_green),
            validation_require_any_positive=not bool(args.validation_allow_flat),
            max_new_active_rules_per_round=max(0, int(args.max_new_active_rules_per_round)),
        )
    )

    cases_raw = read_jsonl(Path(expand_cli_path(args.cases)))
    cases = [CaseSample.from_dict(r) for r in cases_raw]
    validation_samples = cases[: max(0, int(args.validation_max_cases))] if int(args.validation_max_cases) > 0 else []

    codex_rows = [r.to_dict() for r in codex.rules]
    rule_bank_rows = [r.to_dict() for r in rule_bank.rules]
    plan = updater.generate_updated_codex(
        current_codex=codex_rows,
        rule_bank=rule_bank_rows,
        curator_output=curator_out,
        allow_shadow_promotion=args.allow_shadow_promotion,
        validation_samples=validation_samples,
        generator=generator if int(args.validation_max_cases) > 0 else None,
        evaluator=None,
        max_active_rules=int(args.max_active_rules),
        max_new_active_rules_per_round=max(0, int(args.max_new_active_rules_per_round)),
    )
    write_json(out_dir / "codex_update_plan.json", plan)

    updated_codex_path = str(args.write_updated_codex or "").strip()
    if updated_codex_path:
        next_codex = updater.build_next_codex(
            current_codex=codex,
            codex_update_plan=plan,
        )
        ClinicalCodexStore(Path(expand_cli_path(updated_codex_path))).save(next_codex)

    summary = {
        "started_at": started_at,
        "finished_at": utc_now_iso(),
        "output_dir": str(out_dir),
        "codex": str(args.codex),
        "rule_bank": str(args.rule_bank),
        "cases": str(args.cases),
        "num_reflection_files": len(reflection_files),
        "reflection_files": [str(x) for x in reflection_files],
        "num_reflections": len(reflections),
        "num_rule_bank_rules": len(rule_bank_rules),
        "curator_mode": str(args.curator_mode),
        "allow_shadow_promotion": bool(args.allow_shadow_promotion),
        "validation_stage1_cases": int(args.validation_stage1_cases),
        "validation_max_cases": int(args.validation_max_cases),
        "validation_max_candidates": int(args.validation_max_candidates),
        "validation_min_gain_chexbert_all": float(args.validation_min_gain_chexbert_all),
        "validation_min_gain_radgraph": float(args.validation_min_gain_radgraph),
        "validation_min_gain_green": float(args.validation_min_gain_green),
        "validation_allow_flat": bool(args.validation_allow_flat),
        "max_active_rules": int(args.max_active_rules),
        "max_new_active_rules_per_round": int(args.max_new_active_rules_per_round),
        "write_updated_codex": updated_codex_path,
    }
    write_json(out_dir / "summary.json", summary)

    print("[MACE-CURATOR-UPDATER-ONLY] Completed.")
    print(f"[MACE-CURATOR-UPDATER-ONLY] reflections={len(reflections)} MIMIC-CXR={len(reflection_files)}")
    print(f"[MACE-CURATOR-UPDATER-ONLY] output={out_dir}")
    if updated_codex_path:
        print(f"[MACE-CURATOR-UPDATER-ONLY] updated_codex={updated_codex_path}")


if __name__ == "__main__":
    main()






