from __future__ import annotations

import argparse
from pathlib import Path

from mace.config import CuratorConfig, IterationConfig, ReflectorConfig
from mace.generator import APIGeneratorConfig
from mace.orchestrator import MACEOrchestrator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, description="Run one MACE iteration for radiology report generation.")
    p.add_argument("--codex", "--playbook", dest="codex", required=True, help="Path to Clinical Codex json.")
    p.add_argument("--cases", required=True, help="Path to cases jsonl.")
    p.add_argument("--output-dir", required=True, help="Iteration output folder.")
    p.add_argument("--top-k", type=int, default=12, help="Retriever top-k rules.")
    p.add_argument("--mode", choices=["heuristic", "api"], default="heuristic")
    p.add_argument("--api-base", default="", help="API base URL for --mode api. Required when using API-backed generation.")
    p.add_argument("--api-key", default="")
    p.add_argument("--model-name", default="gpt-4o-mini")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-tokens", type=int, default=220)
    p.add_argument(
        "--fail-on-generator-error",
        action="store_true",
        help="Do not silently fallback to heuristic generation when the generator API call fails.",
    )
    p.add_argument("--reflector-mode", choices=["rule", "api"], default="rule")
    p.add_argument("--reflector-model-name", default="", help="Optional. Defaults to --model-name when reflector-mode=api.")
    p.add_argument("--reflector-temperature", type=float, default=0.0)
    p.add_argument("--reflector-max-tokens", type=int, default=1200)
    p.add_argument("--curator-mode", choices=["rule", "api"], default="rule")
    p.add_argument("--curator-model-name", default="", help="Optional. Defaults to --model-name when curator-mode=api.")
    p.add_argument("--curator-temperature", type=float, default=0.0)
    p.add_argument("--curator-max-tokens", type=int, default=1800)
    p.add_argument("--no-update-codex", "--no-update-playbook", dest="no_update_codex", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    gcfg = APIGeneratorConfig(
        mode=args.mode,
        api_base=args.api_base,
        api_key=args.api_key,
        model_name=args.model_name,
        timeout=args.timeout,
        retries=args.retries,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        fail_on_api_error=bool(args.fail_on_generator_error),
    )

    reflector_model = args.reflector_model_name or args.model_name
    curator_model = args.curator_model_name or args.model_name

    rcfg = ReflectorConfig(
        mode=args.reflector_mode,
        api_base=args.api_base,
        api_key=args.api_key,
        model_name=reflector_model,
        timeout=args.timeout,
        retries=args.retries,
        temperature=args.reflector_temperature,
        max_tokens=args.reflector_max_tokens,
    )

    ccfg = CuratorConfig(
        mode=args.curator_mode,
        api_base=args.api_base,
        api_key=args.api_key,
        model_name=curator_model,
        timeout=args.timeout,
        retries=args.retries,
        temperature=args.curator_temperature,
        max_tokens=args.curator_max_tokens,
    )

    cfg = IterationConfig(
        codex_path=Path(args.codex),
        cases_jsonl=Path(args.cases),
        output_dir=Path(args.output_dir),
        retriever_top_k=args.top_k,
        update_codex=not args.no_update_codex,
        generator=gcfg,
        reflector=rcfg,
        curator=ccfg,
    )

    summary = MACEOrchestrator(cfg).run_iteration()
    print("[MACE] Iteration completed.")
    print(f"[MACE] Cases: {summary['num_cases']}")
    print(f"[MACE] Active codex rules: {summary['num_rules_before']} -> {summary['num_rules_after']}")
    print(f"[MACE] Candidate rules: {summary['num_candidate_rules']}")
    print(f"[MACE] EDA discrepancy mode: {args.reflector_mode}")
    print(f"[MACE] EDA aggregation mode: {args.curator_mode}")
    print(f"[MACE] Output: {args.output_dir}")


if __name__ == "__main__":
    main()





