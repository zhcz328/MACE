from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

from mace.config import CuratorConfig, ReflectorConfig
from mace.curator import Curator
from mace.detector_bridge import ensure_detector_output_jsonl
from mace.generator import APIGeneratorConfig, ReportGenerator
from mace.codex_store import ClinicalCodexStore
from mace.codex_updater import CodexUpdater, CodexUpdaterConfig
from mace.rule_state import RuleStateManager, RuleStateManagerConfig
from mace.proposer import (
    FasterRCNNEvidenceProposer,
    FasterRCNNProposerConfig,
    SuspiciousRegionProposer,
    SuspiciousRegionProposerConfig,
    propose_evidence_regions,
)
from mace.radeval_metrics import compute_radeval_scores
from mace.reflector import Reflector
from mace.schema import CaseSample, EvidenceRegion, utc_now_iso
from mace.utils import (
    expand_cli_path,
    parse_path_mappings,
    read_jsonl,
    remap_case_row_paths,
    write_json,
    write_jsonl,
)


def _normalize_topic_text(topic: str) -> str:
    text = re.sub(r"[_\-\s]+", " ", str(topic or "").strip().lower())
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _normalize_text_for_metrics(text: Any) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    return " ".join(s.split())


def _is_invalid_reference_report(text: Any) -> bool:
    t = _normalize_text_for_metrics(text)
    if not t:
        return True
    core = re.sub(r"(?i)\bfindings\s*:\s*", " ", t)
    core = re.sub(r"(?i)\bimpression\s*:\s*", " ", core)
    core = re.sub(r"[^a-zA-Z0-9]+", "", core)
    return core == ""


def _filter_missing_rule_topics(raw_topics: List[str]) -> List[str]:
    anatomy_terms = {
        "left lung",
        "right lung",
        "lung",
        "lungs",
        "mediastinum",
        "carina",
        "abdomen",
    }
    process_terms = {"assessment", "evaluation", "interpretation"}
    drop_contains = {
        "global context",
        "whole image context",
        "wholeimage context",
        "heuristic analysis",
        "neutral region note",
    }
    drop_exact = {"omission", "neutral region note"}
    anatomy_token_set = {
        "left",
        "right",
        "bilateral",
        "lung",
        "lungs",
        "lobe",
        "lobar",
        "zone",
        "region",
        "upper",
        "middle",
        "lower",
        "apical",
        "basal",
        "mediastinal",
        "mediastinum",
        "trachea",
        "carina",
        "heart",
        "cardiac",
        "silhouette",
        "cpa",
        "costophrenic",
        "pleural",
        "hilum",
        "hilar",
    }
    actionable_markers = (
        "mismatch",
        "missing",
        "omission",
        "omit",
        "under",
        "over",
        "exclude",
        "exclusion",
        "support",
        "conflict",
        "inconsistent",
        "contradict",
        "halluc",
        "effusion",
        "pneumothorax",
        "opacity",
        "consolidation",
        "atelect",
        "edema",
        "infiltrate",
        "enlarge",
        "cardiomegaly",
        "airspace",
        "abnormal",
        "lesion",
        "device",
        "tube",
        "line",
    )

    out: List[str] = []
    seen = set()
    for topic in raw_topics or []:
        t = _normalize_topic_text(topic)
        if not t:
            continue
        if t in drop_exact:
            continue
        if any(x in t for x in drop_contains):
            continue
        if t in anatomy_terms:
            continue
        if t in process_terms:
            continue
        has_action = any(k in t for k in actionable_markers)
        # Drop anatomy + pure process suffix topics like "left lung evaluation".
        for suffix in (" assessment", " evaluation", " interpretation"):
            if t.endswith(suffix):
                stem = t[: -len(suffix)].strip()
                if (not stem) or (stem in anatomy_terms) or (not has_action):
                    t = ""
                break
        if not t:
            continue
        # Drop low-actionability anatomy/zone restatements without explicit error/action markers.
        tokens = [x for x in t.split(" ") if x]
        if tokens:
            token_set = set(tokens)
            if token_set.issubset(anatomy_token_set) and not has_action:
                continue
            if (
                len(tokens) <= 5
                and any(x in token_set for x in {"zone", "region", "lung", "mediastinum", "trachea", "carina"})
                and not has_action
            ):
                continue
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _fmt_seconds(seconds: float) -> str:
    sec = max(0, int(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _run_radeval_score(
    *,
    refs: List[str],
    hyps: List[str],
    out_dir: Path,
    enable_radgraph: bool,
    enable_green: bool,
    run_combined: bool,
    green_shards: int,
    radgraph_shards: int,
) -> Dict[str, object]:
    return compute_radeval_scores(
        refs,
        hyps,
        output_dir=out_dir / "radeval_outputs",
        enable_chexbert=True,
        enable_radgraph=bool(enable_radgraph),
        enable_green=bool(enable_green),
        run_combined=bool(run_combined),
        green_shards=int(max(1, int(green_shards))),
        radgraph_shards=int(max(1, int(radgraph_shards))),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, 
        description="Run one round of MACE offline evolution: CNS -> EDA discrepancy distillation -> EDA aggregation -> MVG admission."
    )
    p.add_argument("--codex", "--playbook", dest="codex", required=True, help="Path to current Clinical Codex json.")
    p.add_argument(
        "--rule-bank",
        default="",
        help="Path to rule bank json for EDA rule matching. Default uses --codex.",
    )
    p.add_argument("--cases", required=True, help="Path to cases jsonl.")
    p.add_argument(
        "--max-cases",
        type=int,
        default=640,
        help="Run only first N cases from --cases. 0 means all cases.",
    )
    p.add_argument("--output-dir", required=True, help="Output folder.")
    p.add_argument("--api-base", default="", help="Shared API base URL for API-backed generator/reflector/curator modes.")
    p.add_argument("--api-key", default="")
    p.add_argument("--generator-api-base", default="", help="Optional generator API base override.")
    p.add_argument("--generator-api-key", default="", help="Optional generator API key override.")
    p.add_argument("--reflector-api-base", default="", help="Optional reflector API base override.")
    p.add_argument("--reflector-api-key", default="", help="Optional reflector API key override.")
    p.add_argument("--curator-api-base", default="", help="Optional curator API base override.")
    p.add_argument("--curator-api-key", default="", help="Optional curator API key override.")
    p.add_argument("--generator-prompt", default="", help="Optional custom generator prompt override.")
    p.add_argument(
        "--evidence-prompt-style",
        choices=["compact", "verbose"],
        default="compact",
        help="Evidence prompt rendering style for generator (used when anatomy proposer is enabled).",
    )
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
    p.add_argument("--generator-model", default="gpt-4o-mini")
    p.add_argument("--generator-mode", choices=["api", "heuristic"], default="api")
    p.add_argument("--reflector-model", default="gpt-4o-mini")
    p.add_argument("--curator-model", default="gpt-4o-mini")
    p.add_argument("--reflector-mode", choices=["rule", "api"], default="rule")
    p.add_argument("--curator-mode", choices=["rule", "api"], default="rule")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens-generator", type=int, default=1200)
    p.add_argument("--max-tokens-reflector", type=int, default=2400)
    p.add_argument("--max-tokens-curator", type=int, default=3200)
    p.add_argument(
        "--core-rule-limit",
        type=int,
        default=5,
        help="Maximum number of always-injected core active rules in generator prompt.",
    )
    p.add_argument(
        "--case-specific-rule-limit",
        type=int,
        default=5,
        help="Maximum number of case-specific active rules injected in generator prompt.",
    )
    p.add_argument(
        "--advisory-shadow-rule-limit",
        type=int,
        default=2,
        help="Maximum number of advisory shadow rules injected in generator prompt.",
    )
    p.add_argument("--include-shadow-rules", action="store_true")
    p.add_argument("--include-rule-bank-shadow", action="store_true")
    p.add_argument("--include-rule-bank-deprecated", action="store_true")
    p.add_argument("--emit-codex-update-plan", "--emit-playbook-update-plan", dest="emit_codex_update_plan", action="store_true")
    p.add_argument(
        "--write-updated-codex",
        "--write-updated-playbook",
        dest="write_updated_codex",
        default="",
        help="Optional path to write the next-round Clinical Codex generated from the update plan.",
    )
    p.add_argument(
        "--allow-shadow-promotion",
        action="store_true",
        help="Allow promoting shadow_rule_drafts into the updated Clinical Codex draft. Default is disabled.",
    )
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
        "--validation-enable-green",
        action="store_true",
        help="Enable GREEN during MVG validation scoring (disabled by default to reduce OOM risk).",
    )
    # Deprecated aliases for backward compatibility.
    p.add_argument("--validation-min-gain-b4", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument("--validation-min-gain-rl", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument("--validation-min-gain-mtr", type=float, default=None, help=argparse.SUPPRESS)
    p.add_argument(
        "--validation-allow-flat",
        action="store_true",
        help="Allow accepting a candidate rule with zero gains as long as all min-gain floors are met.",
    )
    p.add_argument(
        "--validation-single-stage",
        action="store_true",
        help="Run only stage-1 validation once and skip stage-2 re-validation.",
    )
    p.add_argument(
        "--max-active-rules",
        type=int,
        default=6,
        help="Hard cap for active rules in the updated Clinical Codex.",
    )
    p.add_argument(
        "--max-new-active-rules-per-round",
        type=int,
        default=0,
        help="Cap newly promoted active rules in this round (0 means unlimited).",
    )
    p.add_argument(
        "--rule-state-path",
        default="",
        help="Optional JSON path for multi-round shadow rule state. Defaults to <output-dir>/shadow_rule_state.json.",
    )
    p.add_argument(
        "--round-index",
        type=int,
        default=0,
        help="Current round index for multi-round rule-state update (0 auto-increments from existing state).",
    )
    p.add_argument(
        "--progress-every",
        type=int,
        default=1,
        help="Print case-level progress every N cases. Set 0 to disable.",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Parallel workers for case-level processing. 1 means sequential.",
    )
    p.add_argument(
        "--path-map",
        action="append",
        default=[],
        help="Optional path prefix mapping in form SRC=DST. Repeatable. Example: /data/project=/workspace/project",
    )
    p.add_argument("--use-anatomy-proposer", action="store_true")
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
        help="Optional model override for suspicious-region proposer (default: --generator-model).",
    )
    p.add_argument(
        "--suspicious-region-max-tokens",
        type=int,
        default=400,
        help="Max tokens for suspicious-region proposer API call.",
    )
    p.add_argument(
        "--detector-checkpoint",
        default="",
        help="Reserved for future direct detector inference. Current MVP does NOT run checkpoint inside the MACE evolution loop.",
    )
    p.add_argument(
        "--detector-input",
        default="",
        help="Auto detector input root/file when --detector-output-jsonl is not provided.",
    )
    p.add_argument("--detector-config", default="", help="Optional detector config path; supports label_map JSON.")
    p.add_argument(
        "--detector-output-jsonl",
        default="",
        help="Required in current MVP: precomputed detector outputs JSONL with per-case detections.",
    )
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
    p.add_argument(
        "--region-organized-prompt",
        action="store_true",
        help="Use region-organized prompt block that merges per-region bbox and per-region rules.",
    )
    p.add_argument("--region-analyzer-model", default="")
    p.add_argument("--region-analyzer-mode", choices=["heuristic", "api"], default="heuristic")
    p.add_argument(
        "--region-analyzer-workers",
        type=int,
        default=1,
        help="Parallel API workers per case for region analyzer. 1 means sequential.",
    )
    p.add_argument("--use-region-aware-reflection", action="store_true")
    p.add_argument("--score", action="store_true", help="Run RadEval scoring after generation.")
    p.add_argument("--score-refs", default="", help="Unused legacy option kept for compatibility.")
    p.add_argument("--score-meteor", action="store_true", help="Unused legacy option kept for compatibility.")
    p.add_argument("--score-output", default="", help="Optional score json output path (default: <output-dir>/score.json).")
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
        "--resume",
        action="store_true",
        help="Resume from existing outputs in --output-dir by skipping completed case_ids.",
    )
    p.add_argument(
        "--fail-on-generator-error",
        action="store_true",
        help="Do not silently fallback to heuristic generation when the generator API call fails.",
    )
    args = p.parse_args()
    if args.validation_min_gain_b4 is not None:
        args.validation_min_gain_chexbert_all = float(args.validation_min_gain_b4)
    if args.validation_min_gain_rl is not None:
        args.validation_min_gain_radgraph = float(args.validation_min_gain_rl)
    if args.validation_min_gain_mtr is not None:
        args.validation_min_gain_green = float(args.validation_min_gain_mtr)
    return args


def main() -> None:
    args = parse_args()
    started_at = utc_now_iso()
    started_ts = time.time()
    out_dir = Path(expand_cli_path(args.output_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    def _safe_read_jsonl(path: Path) -> List[Dict[str, Any]]:
        try:
            return read_jsonl(path)
        except Exception:
            return []

    def _safe_read_json(path: Path) -> Dict[str, Any]:
        try:
            if not path.exists() or not path.is_file():
                return {}
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    generation_rows: List[Dict] = []
    reflection_rows: List[Dict] = []
    proposal_rows: List[Dict] = []
    suspicious_region_rows: List[Dict] = []
    generator_evidence_usage_rows: List[Dict] = []
    region_reflection_rows: List[Dict] = []
    validation_eval_logs: List[Dict] = []
    validation_cache_stats: Dict[str, int] = {"hit": 0, "miss": 0}
    resumed_case_ids: set[str] = set()

    if bool(args.resume):
        generation_rows = _safe_read_jsonl(out_dir / "generation_outputs.jsonl")
        reflection_rows = _safe_read_jsonl(out_dir / "reflection_outputs.jsonl")
        proposal_rows = _safe_read_jsonl(out_dir / "evidence_proposals.jsonl")
        suspicious_region_rows = _safe_read_jsonl(out_dir / "suspicious_region_hypotheses.jsonl")
        generator_evidence_usage_rows = _safe_read_jsonl(out_dir / "generator_evidence_usage.jsonl")
        region_reflection_rows = _safe_read_jsonl(out_dir / "region_aware_reflection.jsonl")
        validation_eval_logs = _safe_read_jsonl(out_dir / "validation_eval_logs.jsonl")
        cache_obj = _safe_read_json(out_dir / "validation_cache_stats.json")
        if isinstance(cache_obj, dict):
            validation_cache_stats["hit"] = int(cache_obj.get("hit", 0) or 0)
            validation_cache_stats["miss"] = int(cache_obj.get("miss", 0) or 0)
        resumed_case_ids = {
            str(r.get("case_id", "")).strip()
            for r in generation_rows
            if isinstance(r, dict) and str(r.get("case_id", "")).strip()
        }
        if resumed_case_ids:
            print(f"[MACE-PROMPT-CHAIN][RESUME] found_completed_cases={len(resumed_case_ids)} in {out_dir}")

    store = ClinicalCodexStore(Path(expand_cli_path(args.codex)))
    codex = store.load()
    if args.include_shadow_rules:
        selected_rules = [r for r in codex.rules if r.status in {"active", "shadow"}]
    else:
        selected_rules = [r for r in codex.rules if r.status == "active"]

    rule_bank_path = Path(expand_cli_path(args.rule_bank)) if args.rule_bank else Path(expand_cli_path(args.codex))
    if args.rule_bank and (not rule_bank_path.exists() or not rule_bank_path.is_file()):
        raise FileNotFoundError(
            f"--rule-bank file not found: {rule_bank_path}. "
            "Please verify the path, otherwise rule bank will silently degrade to empty."
        )
    rule_bank = ClinicalCodexStore(rule_bank_path).load()
    rule_bank_rules = [r for r in rule_bank.rules if r.status == "active"]
    if args.include_rule_bank_shadow:
        rule_bank_rules.extend([r for r in rule_bank.rules if r.status == "shadow"])
    if args.include_rule_bank_deprecated:
        rule_bank_rules.extend([r for r in rule_bank.rules if r.status == "deprecated"])
    # Deduplicate in case status flags overlap.
    rule_bank_rules = list({r.rule_id: r for r in rule_bank_rules}.values())

    cases_raw = read_jsonl(Path(expand_cli_path(args.cases)))
    path_mappings = parse_path_mappings(getattr(args, "path_map", []))
    if path_mappings:
        cases_raw = [remap_case_row_paths(r, path_mappings) for r in cases_raw]
    if args.max_cases and args.max_cases > 0:
        cases_raw = cases_raw[: args.max_cases]
    if resumed_case_ids:
        before = len(cases_raw)
        cases_raw = [
            r
            for r in cases_raw
            if str((r or {}).get("case_id", "")).strip() not in resumed_case_ids
        ]
        skipped = before - len(cases_raw)
        print(f"[MACE-PROMPT-CHAIN][RESUME] skipped_cases={skipped} pending_cases={len(cases_raw)}")

    resolved_detector_output_jsonl = ensure_detector_output_jsonl(
        use_anatomy_proposer=bool(args.use_anatomy_proposer),
        detector_output_jsonl=str(args.detector_output_jsonl or ""),
        detector_checkpoint=str(args.detector_checkpoint or ""),
        detector_input=str(args.detector_input or ""),
        cases_rows=cases_raw,
        output_dir=out_dir,
        batch_size=int(args.detector_batch_size),
        score_threshold=float(args.detector_score_threshold),
        force_regenerate=bool(args.detector_refresh),
    )
    if bool(args.use_anatomy_proposer):
        print(
            f"[MACE-PROMPT-CHAIN][DETECTOR] refresh={bool(args.detector_refresh)} "
            f"detector_output_jsonl={resolved_detector_output_jsonl}"
        )
    cases = [CaseSample.from_dict(r) for r in cases_raw]

    generator = ReportGenerator(
        APIGeneratorConfig(
            mode=str(args.generator_mode),
            api_base=args.generator_api_base or args.api_base,
            api_key=args.generator_api_key or args.api_key,
            model_name=args.generator_model,
            timeout=args.timeout,
            retries=args.retries,
            temperature=args.temperature,
            max_tokens=args.max_tokens_generator,
            prompt_override=args.generator_prompt or "",
            core_rule_limit=max(0, int(args.core_rule_limit)),
            case_specific_rule_limit=max(0, int(args.case_specific_rule_limit)),
            advisory_shadow_rule_limit=max(0, int(args.advisory_shadow_rule_limit)),
            rule_state_path=(
                str(expand_cli_path(args.rule_state_path))
                if str(args.rule_state_path or "").strip()
                else str(out_dir / "shadow_rule_state.json")
            ),
            detector_tool_max_calls=0,
            fixed_region_prior_prompt=True,
            region_organized_prompt=bool(args.region_organized_prompt),
            fail_on_api_error=bool(args.fail_on_generator_error),
        )
    )
    reflector = Reflector(
        ReflectorConfig(
            mode=args.reflector_mode,
            api_base=args.reflector_api_base or args.api_base,
            api_key=args.reflector_api_key or args.api_key,
            model_name=args.reflector_model,
            timeout=args.timeout,
            retries=args.retries,
            temperature=args.temperature,
            max_tokens=args.max_tokens_reflector,
        )
    )
    curator = Curator(
        CuratorConfig(
            mode=args.curator_mode,
            api_base=args.curator_api_base or args.api_base,
            api_key=args.curator_api_key or args.api_key,
            model_name=args.curator_model,
            timeout=args.timeout,
            retries=args.retries,
            temperature=args.temperature,
            max_tokens=args.max_tokens_curator,
        )
    )
    proposer = None
    suspicious_region_proposer = None
    if args.use_anatomy_proposer:
        proposer = FasterRCNNEvidenceProposer(
            FasterRCNNProposerConfig(
                detector_checkpoint=args.detector_checkpoint,
                detector_config=args.detector_config,
                detector_output_jsonl=resolved_detector_output_jsonl,
                top_k=int(args.region_top_k),
                save_region_crops=bool(args.save_region_crops),
            )
        )
        if bool(args.use_suspicious_region_proposer):
            suspicious_region_proposer = SuspiciousRegionProposer(
                SuspiciousRegionProposerConfig(
                    api_base=args.api_base,
                    api_key=args.api_key,
                    model_name=(args.suspicious_region_model or args.generator_model),
                    timeout=args.timeout,
                    retries=args.retries,
                    temperature=args.temperature,
                    max_tokens=int(args.suspicious_region_max_tokens),
                    top_k=int(max(1, int(args.suspicious_region_top_k))),
                )
            )

    all_missing_topics: List[str] = []
    for row in reflection_rows:
        if not isinstance(row, dict):
            continue
        mts = row.get("missing_rule_topics", [])
        if isinstance(mts, list):
            all_missing_topics.extend([str(x).strip() for x in mts if str(x).strip()])
    total_cases = len(cases)
    print(
        f"[MACE-PROMPT-CHAIN] Starting pending cases={total_cases}"
        + (f" (resume_loaded={len(resumed_case_ids)})" if resumed_case_ids else "")
    )

    def _run_case(item: tuple[int, CaseSample]) -> Dict:
        idx, sample = item
        evidence_regions: List[EvidenceRegion] = []
        suspicious_candidates: List[Dict[str, Any]] = []
        if proposer is not None:
            evidence_regions = propose_evidence_regions(
                case=sample,
                detector=proposer,
                output_dir=out_dir,
                top_k=int(args.region_top_k),
                suspected_anatomical_tags=None,
                suspicious_strict=False,
            )
        gen = generator.generate_from_evidence(
            sample=sample,
            selected_rules=selected_rules,
            evidence_regions=evidence_regions,
            region_observations=[],
        )
        pred_report = gen["pred_report"]
        refl = reflector.reflect_from_codex(
            sample=sample,
            pred_report=pred_report,
            report_facts=None,
            selected_rules=selected_rules,
            used_rule_ids=gen.get("used_rule_ids", []),
            rule_bank_rules=rule_bank_rules,
            evidence_regions=evidence_regions,
            region_observations=[],
            enable_region_aware=bool(args.use_region_aware_reflection),
        )
        missing_topics = refl.get("missing_rule_topics", [])
        filtered_missing_topics: List[str] = []
        if isinstance(missing_topics, list):
            filtered_missing_topics = _filter_missing_rule_topics([str(t) for t in missing_topics if str(t).strip()])
        refl["missing_rule_topics"] = filtered_missing_topics
        region_refl = refl.get("region_aware", {}) if isinstance(refl.get("region_aware"), dict) else {}
        return {
            "_idx": idx,
            "sample": sample,
            "gen": gen,
            "refl": refl,
            "evidence_regions": evidence_regions,
            "suspicious_candidates": suspicious_candidates,
            "filtered_missing_topics": filtered_missing_topics,
            "region_refl": region_refl,
        }

    pending_cases = [(idx, sample) for idx, sample in enumerate(cases, start=1)]
    workers = max(1, int(args.num_workers))
    processed = 0
    case_results: List[Dict] = []

    if workers <= 1:
        for item in pending_cases:
            out = _run_case(item)
            case_results.append(out)
            processed += 1
            if args.progress_every > 0 and (processed % args.progress_every == 0 or processed == total_cases):
                elapsed = max(0.0, time.time() - started_ts)
                avg_case = elapsed / processed if processed else 0.0
                eta = max(0.0, avg_case * (total_cases - processed))
                print(
                    f"[MACE-PROMPT-CHAIN][PROGRESS] {processed}/{total_cases} "
                    f"elapsed={_fmt_seconds(elapsed)} avg={avg_case:.2f}s/case eta={_fmt_seconds(eta)}"
                )
    else:
        print(f"[MACE-PROMPT-CHAIN][PARALLEL] num_workers={workers} pending_cases={len(pending_cases)}")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(_run_case, item): item for item in pending_cases}
            for fut in as_completed(fut_map):
                idx, sample = fut_map[fut]
                try:
                    out = fut.result()
                except Exception as exc:
                    raise RuntimeError(
                        f"Case failed in parallel worker: index={idx} case_id={sample.case_id} err={exc}"
                    ) from exc
                case_results.append(out)
                processed += 1
                if args.progress_every > 0 and (processed % args.progress_every == 0 or processed == total_cases):
                    elapsed = max(0.0, time.time() - started_ts)
                    avg_case = elapsed / processed if processed else 0.0
                    eta = max(0.0, avg_case * (total_cases - processed))
                    print(
                        f"[MACE-PROMPT-CHAIN][PROGRESS] {processed}/{total_cases} "
                        f"elapsed={_fmt_seconds(elapsed)} avg={avg_case:.2f}s/case eta={_fmt_seconds(eta)}"
                    )

    case_results.sort(key=lambda x: int(x.get("_idx", 0)))
    for out in case_results:
        sample: CaseSample = out["sample"]
        gen = out["gen"]
        refl = out["refl"]
        evidence_regions: List[EvidenceRegion] = out["evidence_regions"]
        suspicious_candidates: List[Dict[str, Any]] = out.get("suspicious_candidates", [])
        filtered_missing_topics: List[str] = out["filtered_missing_topics"]
        region_refl = out["region_refl"]

        print(
            f"[MACE-PROMPT-CHAIN][REFLECTOR] case={sample.case_id} "
            f"backend={refl.get('reflector_backend', 'unknown')} "
            f"route={refl.get('reflector_route', 'unknown')}"
        )
        if refl.get("reflector_api_error"):
            print(f"[MACE-PROMPT-CHAIN][REFLECTOR][API-ERROR] {refl.get('reflector_api_error')}")

        all_missing_topics.extend(filtered_missing_topics)
        pred_report = gen["pred_report"]
        generation_rows.append(
            {
                "case_id": sample.case_id,
                "pred_report": pred_report,
                "prompt_snapshot": gen.get("prompt_snapshot", ""),
                "used_rule_ids": gen.get("used_rule_ids", []),
                "used_evidence_region_ids": gen.get("used_evidence_region_ids", []),
                "detector_tool": dict(gen.get("detector_tool", {}) or {}),
            }
        )
        if suspicious_candidates:
            suspicious_region_rows.append(
                {
                    "case_id": sample.case_id,
                    "suspicious_regions": suspicious_candidates,
                }
            )
        if evidence_regions:
            proposal_rows.append(
                {
                    "case_id": sample.case_id,
                    "regions": [r.to_dict() for r in evidence_regions],
                }
            )
            generator_evidence_usage_rows.append(
                {
                    "case_id": sample.case_id,
                    "used_evidence_region_ids": gen.get("used_evidence_region_ids", []),
                    "used_rule_ids": gen.get("used_rule_ids", []),
                    "num_regions": len(evidence_regions),
                    "detector_tool": dict(gen.get("detector_tool", {}) or {}),
                }
            )
            if region_refl:
                region_reflection_rows.append(region_refl)
        reflection_rows.append({"case_id": sample.case_id, **refl})

    curator_out = curator.curate_from_reflections(
        reflections=reflection_rows,
        rule_bank_rules=rule_bank_rules,
    )
    if args.curator_mode == "api":
        raw_txt = getattr(curator, "last_api_raw", "") or ""
        if raw_txt.strip():
            (out_dir / "curator_api_raw.txt").write_text(raw_txt, encoding="utf-8")
        api_diag = {
            "curator_mode": args.curator_mode,
            "has_raw_output": bool(raw_txt.strip()),
            "raw_output_chars": len(raw_txt),
            "api_error": getattr(curator, "last_api_error", "") or "",
            "parse_debug": getattr(curator, "last_api_parse_debug", None),
            "raw_preview_head": raw_txt[:300],
            "raw_preview_tail": raw_txt[-300:] if len(raw_txt) > 300 else raw_txt,
        }
        write_json(out_dir / "curator_api_debug.json", api_diag)

    codex_update_plan = {}
    rule_state_summary: Dict[str, Any] = {}
    rule_state_path_resolved = ""
    prior_rule_state: Dict[str, Any] = {}
    write_updated_codex = bool(str(args.write_updated_codex).strip())
    if args.emit_codex_update_plan or write_updated_codex:
        updater = CodexUpdater(
            CodexUpdaterConfig(
                validation_subset_size=max(0, int(args.validation_max_cases)),
                validation_stage1_size=max(0, int(args.validation_stage1_cases)),
                max_validation_candidates=max(0, int(args.validation_max_candidates)),
                validation_min_gain_chexbert_all_micro_f1=float(args.validation_min_gain_chexbert_all),
                validation_min_gain_radgraph_simple=float(args.validation_min_gain_radgraph),
                validation_min_gain_green=float(args.validation_min_gain_green),
                validation_enable_green=bool(args.validation_enable_green),
                validation_require_any_positive=not bool(args.validation_allow_flat),
                validation_single_stage=bool(args.validation_single_stage),
                max_new_active_rules_per_round=max(0, int(args.max_new_active_rules_per_round)),
            )
        )
        codex_rows = [r.to_dict() for r in codex.rules]
        rule_bank_rows = [r.to_dict() for r in rule_bank.rules]
        validation_samples = cases[: max(0, int(args.validation_max_cases))] if int(args.validation_max_cases) > 0 else []
        cached_regions_by_case = {
            str(r.get("case_id", "")).strip(): [EvidenceRegion.from_dict(x) for x in (r.get("regions", []) or [])]
            for r in proposal_rows
            if isinstance(r, dict) and str(r.get("case_id", "")).strip()
        }
        cached_suspicious_by_case: Dict[str, List[str]] = {}
        for r in suspicious_region_rows:
            if not isinstance(r, dict):
                continue
            cid = str(r.get("case_id", "")).strip()
            if not cid:
                continue
            rows = r.get("suspicious_regions", []) if isinstance(r.get("suspicious_regions", []), list) else []
            cached_suspicious_by_case[cid] = [
                str(x.get("anatomical_tag", "")).strip()
                for x in rows
                if isinstance(x, dict) and str(x.get("anatomical_tag", "")).strip()
            ]

        def _validation_evaluator(*, rules, samples, generator):
            refs: List[str] = []
            hyps: List[str] = []
            validation_artifact_dir = out_dir / "validation_artifacts"
            validation_artifact_dir.mkdir(parents=True, exist_ok=True)
            eval_rule_ids = [str(getattr(r, "rule_id", "")) for r in (rules or [])]
            eval_rule_summaries = []
            for r in (rules or []):
                ins = getattr(r, "instruction", None)
                summary = str(getattr(ins, "summary", "") or "").strip()
                if summary:
                    eval_rule_summaries.append(summary)
            for sample in samples:
                cache_hit = False
                evidence_regions = []
                if proposer is not None:
                    case_id = str(sample.case_id)
                    cached = cached_regions_by_case.get(case_id)
                    if cached is not None:
                        evidence_regions = cached
                        cache_hit = True
                        validation_cache_stats["hit"] += 1
                    else:
                        validation_cache_stats["miss"] += 1
                        evidence_regions = propose_evidence_regions(
                            case=sample,
                            detector=proposer,
                            output_dir=validation_artifact_dir,
                            top_k=int(args.region_top_k),
                            suspected_anatomical_tags=None,
                            suspicious_strict=False,
                        )
                        cached_regions_by_case[case_id] = evidence_regions
                out = generator.generate_from_evidence(
                    sample=sample,
                    selected_rules=rules,
                    evidence_regions=evidence_regions,
                    region_observations=[],
                )
                prompt_snapshot = str(out.get("prompt_snapshot", "") or "")
                prompt_hit_summary = False
                if prompt_snapshot and eval_rule_summaries:
                    low = prompt_snapshot.lower()
                    prompt_hit_summary = any(s.lower() in low for s in eval_rule_summaries if s)
                validation_eval_logs.append(
                    {
                        "case_id": str(sample.case_id),
                        "rule_ids": eval_rule_ids,
                        "num_rules": len(eval_rule_ids),
                        "cache_hit": bool(cache_hit),
                        "prompt_chars": len(prompt_snapshot),
                        "prompt_has_rule_summary": bool(prompt_hit_summary),
                    }
                )
                ref = _normalize_text_for_metrics(sample.ref_report)
                if _is_invalid_reference_report(ref):
                    continue
                refs.append(ref)
                hyps.append(_normalize_text_for_metrics(out.get("pred_report", "")))
            metrics = updater._compute_metrics(refs, hyps)
            metrics.update(CodexUpdater._report_distribution_stats(hyps))
            return metrics

        rule_state_path = (
            Path(expand_cli_path(args.rule_state_path))
            if str(args.rule_state_path or "").strip()
            else (out_dir / "shadow_rule_state.json")
        )
        rule_state_mgr = RuleStateManager(RuleStateManagerConfig())
        prior_state = rule_state_mgr.load(rule_state_path)
        prior_rule_state = prior_state
        prior_state_snapshot = deepcopy(prior_state)

        codex_update_plan = updater.generate_updated_codex(
            current_codex=codex_rows,
            rule_bank=rule_bank_rows,
            curator_output=curator_out,
            rule_state=prior_rule_state,
            allow_shadow_promotion=args.allow_shadow_promotion,
            validation_samples=validation_samples,
            generator=generator if int(args.validation_max_cases) > 0 else None,
            evaluator=_validation_evaluator if int(args.validation_max_cases) > 0 else None,
            max_active_rules=int(args.max_active_rules),
            max_new_active_rules_per_round=max(0, int(args.max_new_active_rules_per_round)),
        )
        inferred_round = int(prior_state.get("meta", {}).get("last_round", 0) or 0) + 1
        round_idx = int(args.round_index) if int(args.round_index) > 0 else int(inferred_round)
        updated_state = rule_state_mgr.update_from_round(
            state=prior_state,
            round_idx=round_idx,
            curator_output=curator_out,
            codex_update_plan=codex_update_plan,
        )
        prev_rows = (
            prior_state_snapshot.get("rules", {})
            if isinstance(prior_state_snapshot.get("rules", {}), dict)
            else {}
        )
        new_rows = updated_state.get("rules", {}) if isinstance(updated_state.get("rules", {}), dict) else {}
        transition_counter: Dict[str, int] = {}
        for rid, row in new_rows.items():
            if not isinstance(row, dict):
                continue
            old_state = str((prev_rows.get(rid, {}) if isinstance(prev_rows.get(rid, {}), dict) else {}).get("current_state", "")).strip()
            new_state = str(row.get("current_state", "")).strip()
            if old_state != new_state:
                key = f"{old_state or 'none'}->{new_state or 'none'}"
                transition_counter[key] = int(transition_counter.get(key, 0)) + 1
        updated_state["transition_summary"] = dict(transition_counter)
        rule_state_mgr.save(rule_state_path, updated_state)
        state_rules = updated_state.get("rules", {}) if isinstance(updated_state.get("rules", {}), dict) else {}

        # Backfill plan output with the same state snapshot that is written to disk.
        # This keeps codex_update_plan.json aligned with shadow_rule_state.json in the same run.
        def _norm_topic_local(topic: str) -> str:
            return "_".join(
                [x for x in "".join(ch if ch.isalnum() else "_" for ch in str(topic).lower()).split("_") if x]
            )

        state_by_topic_local: Dict[str, Dict[str, Any]] = {}
        state_by_topic_norm_local: Dict[str, Dict[str, Any]] = {}
        for rid_local, srow in state_rules.items():
            if not isinstance(srow, dict):
                continue
            t_local = str(srow.get("topic", "")).strip().lower()
            if not t_local:
                continue
            prev = state_by_topic_local.get(t_local)
            cur_support = int(srow.get("cumulative_support", 0) or 0)
            prev_support = int((prev or {}).get("cumulative_support", 0) or 0)
            if (prev is None) or (cur_support >= prev_support):
                state_by_topic_local[t_local] = srow
                nt_local = _norm_topic_local(t_local)
                prev_norm = state_by_topic_norm_local.get(nt_local)
                prev_norm_support = int((prev_norm or {}).get("cumulative_support", 0) or 0)
                if (prev_norm is None) or (cur_support >= prev_norm_support):
                    state_by_topic_norm_local[nt_local] = srow

        topic_by_rule_id: Dict[str, str] = {}
        for _row in (curator_out.get("shadow_rule_drafts", []) or []):
            if isinstance(_row, dict):
                _rid = str(_row.get("rule_id", "")).strip()
                if _rid:
                    topic_by_rule_id[_rid] = str(_row.get("topic", "")).strip()
        for _row in (curator_out.get("evidence_usage_rule_drafts", []) or []):
            if isinstance(_row, dict):
                _rid = str(_row.get("rule_id", "")).strip()
                if _rid and (_rid not in topic_by_rule_id):
                    topic_by_rule_id[_rid] = str(_row.get("topic", "")).strip()
        for _row in (curator_out.get("prototype_rule_drafts", []) or []):
            if isinstance(_row, dict):
                _rid = str(_row.get("rule_id", "")).strip()
                if _rid and (_rid not in topic_by_rule_id):
                    topic_by_rule_id[_rid] = str(_row.get("topic", "")).strip()

        def _resolve_state_row_local(rule_id: str, topic: str = "") -> tuple[Dict[str, Any], str]:
            rid_local = str(rule_id or "").strip()
            if rid_local:
                by_id = state_rules.get(rid_local, {})
                if isinstance(by_id, dict) and by_id:
                    return by_id, "rule_id"
            topic_local = str(topic or "").strip().lower()
            if topic_local:
                by_topic = state_by_topic_local.get(topic_local, {})
                if isinstance(by_topic, dict) and by_topic:
                    return by_topic, "topic"
                by_topic_norm = state_by_topic_norm_local.get(_norm_topic_local(topic_local), {})
                if isinstance(by_topic_norm, dict) and by_topic_norm:
                    return by_topic_norm, "normalized_topic"
            return {}, "none"

        def _inject_state_fields(base: Dict[str, Any], state_row: Dict[str, Any], match_source: str) -> Dict[str, Any]:
            out = dict(base or {})
            out["current_state"] = str((state_row or {}).get("current_state", "") or "")
            out["rounds_observed"] = int((state_row or {}).get("rounds_observed", 0) or 0)
            out["promotion_candidate_count"] = int((state_row or {}).get("promotion_candidate_count", 0) or 0)
            out["cumulative_support"] = int((state_row or {}).get("cumulative_support", 0) or 0)
            out["recent_support"] = int((state_row or {}).get("recent_support", 0) or 0)
            out["cumulative_primary_gain_mean"] = float((state_row or {}).get("cumulative_primary_gain_mean", 0.0) or 0.0)
            out["template_revision_needed"] = bool((state_row or {}).get("template_revision_needed", False))
            out["template_revision_priority"] = float((state_row or {}).get("template_revision_priority", 0.0) or 0.0)
            out["template_revision_reason"] = str((state_row or {}).get("template_revision_reason", "") or "")
            out["state_row_resolved"] = bool(state_row)
            out["state_match_source"] = str(match_source)
            return out

        # 1) candidate_selection_summary.entered_candidates[*]
        css = codex_update_plan.get("candidate_selection_summary", {})
        if isinstance(css, dict):
            entered = css.get("entered_candidates", [])
            if isinstance(entered, list):
                patched_entered: List[Dict[str, Any]] = []
                for item in entered:
                    if not isinstance(item, dict):
                        continue
                    rid_local = str(item.get("rule_id", "")).strip()
                    topic_local = str(item.get("topic", "")).strip() or str(topic_by_rule_id.get(rid_local, "")).strip()
                    srow, msrc = _resolve_state_row_local(rid_local, topic_local)
                    patched_entered.append(_inject_state_fields(item, srow, msrc))
                css["entered_candidates"] = patched_entered
            codex_update_plan["candidate_selection_summary"] = css

        # 2) validation_details[*].candidate_gate
        vdetails = codex_update_plan.get("validation_details", [])
        if isinstance(vdetails, list):
            patched_vdetails: List[Dict[str, Any]] = []
            for d in vdetails:
                if not isinstance(d, dict):
                    patched_vdetails.append(d)
                    continue
                rid_local = str(d.get("rule_id", "")).strip()
                gate = d.get("candidate_gate", {}) if isinstance(d.get("candidate_gate", {}), dict) else {}
                topic_local = (
                    str(gate.get("topic", "")).strip()
                    or str(d.get("topic", "")).strip()
                    or str(topic_by_rule_id.get(rid_local, "")).strip()
                )
                srow, msrc = _resolve_state_row_local(rid_local, topic_local)
                d["candidate_gate"] = _inject_state_fields(gate, srow, msrc)
                patched_vdetails.append(d)
            codex_update_plan["validation_details"] = patched_vdetails

        # 3) cross_round_priority_summary.top_candidates[*].state
        crps = codex_update_plan.get("cross_round_priority_summary", {})
        if isinstance(crps, dict):
            tops = crps.get("top_candidates", [])
            if isinstance(tops, list):
                patched_tops: List[Dict[str, Any]] = []
                for item in tops:
                    if not isinstance(item, dict):
                        continue
                    rid_local = str(item.get("rule_id", "")).strip()
                    topic_local = str(topic_by_rule_id.get(rid_local, "")).strip()
                    srow, _ = _resolve_state_row_local(rid_local, topic_local)
                    patched = dict(item)
                    patched["state"] = str((srow or {}).get("current_state", "") or "")
                    patched_tops.append(patched)
                crps["top_candidates"] = patched_tops
            codex_update_plan["cross_round_priority_summary"] = crps

        # 4) template_revision_queue from full updated state snapshot
        codex_update_plan["template_revision_queue"] = sorted(
            [
                {
                    "rule_id": str(rid_local),
                    "topic": str(srow.get("topic", "") or ""),
                    "template_revision_needed": bool(srow.get("template_revision_needed", False)),
                    "template_revision_priority": float(srow.get("template_revision_priority", 0.0) or 0.0),
                    "template_revision_reason": str(srow.get("template_revision_reason", "") or ""),
                    "current_state": str(srow.get("current_state", "") or ""),
                    "last_decision_type": str(srow.get("last_decision_type", "") or ""),
                    "last_decision_reason": str(srow.get("last_decision_reason", "") or ""),
                }
                for rid_local, srow in state_rules.items()
                if isinstance(srow, dict) and bool(srow.get("template_revision_needed", False))
            ],
            key=lambda x: (float(x.get("template_revision_priority", 0.0)), str(x.get("rule_id", ""))),
            reverse=True,
        )
        codex_update_plan["template_proposals"] = sorted(
            [
                {
                    "topic": str(srow.get("topic", "") or ""),
                    "rule_id": str(rid_local),
                    "support_count": int(srow.get("recent_support", 0) or 0),
                    "rounds_observed": int(srow.get("rounds_observed", 0) or 0),
                    "prototype_maturity_mean": float(srow.get("prototype_maturity_mean", 0.0) or 0.0),
                    "common_failure_boundaries": list(srow.get("common_failure_boundaries", []) or []),
                    "suggested_template_title": f"Template: {str(srow.get('topic', '') or '').replace('_', ' ').title()}",
                    "suggested_trigger": "Use this template when the image supports the target finding pattern, or when Findings already preserves a clinically relevant abnormality that must remain internally consistent in Impression.",
                    "suggested_do": [
                        "Preserve supported abnormality or comparison information.",
                        "Keep side, location, and severity detail when supported.",
                        "Use conservative wording when certainty is limited.",
                        "Maintain consistency between Findings and Impression.",
                    ],
                    "suggested_dont": [
                        "Do not erase supported abnormality with broad normal-template wording.",
                        "Do not negate supported findings in Impression.",
                        "Do not upgrade equivocal evidence into a stronger unsupported conclusion.",
                        "Do not drop side, location, or severity detail that is already supported.",
                    ],
                    "proposal_reason": str(srow.get("template_proposal_reason", "") or "repeated_prototype_topic_with_stable_boundary"),
                }
                for rid_local, srow in state_rules.items()
                if isinstance(srow, dict) and bool(srow.get("template_proposal_ready", False))
            ],
            key=lambda x: (float(x.get("prototype_maturity_mean", 0.0)), int(x.get("rounds_observed", 0))),
            reverse=True,
        )

        state_counter: Dict[str, int] = {}
        for row in state_rules.values():
            if not isinstance(row, dict):
                continue
            st = str(row.get("current_state", "")).strip() or "unknown"
            state_counter[st] = int(state_counter.get(st, 0)) + 1
        rule_state_path_resolved = str(rule_state_path)
        rule_state_summary = {
            "rule_state_path": str(rule_state_path),
            "round_index": int(round_idx),
            "num_tracked_rules": int(len(state_rules)),
            "state_counts": state_counter,
            "state_transition_summary": dict(transition_counter),
        }
        codex_update_plan["cross_round_state_summary"] = dict(rule_state_summary)
        codex_update_plan["state_transition_summary"] = dict(transition_counter)
        if write_updated_codex:
            next_codex = updater.build_next_codex(
                current_codex=codex,
                codex_update_plan=codex_update_plan,
            )
            ClinicalCodexStore(Path(expand_cli_path(args.write_updated_codex))).save(next_codex)

    write_jsonl(out_dir / "generation_outputs.jsonl", generation_rows)
    write_jsonl(out_dir / "reflection_outputs.jsonl", reflection_rows)
    if proposer is not None:
        write_jsonl(out_dir / "evidence_proposals.jsonl", proposal_rows)
        if suspicious_region_rows:
            write_jsonl(out_dir / "suspicious_region_hypotheses.jsonl", suspicious_region_rows)
        write_jsonl(out_dir / "generator_evidence_usage.jsonl", generator_evidence_usage_rows)
        if args.use_region_aware_reflection:
            write_jsonl(out_dir / "region_aware_reflection.jsonl", region_reflection_rows)
    write_json(out_dir / "missing_rule_topics.json", {"missing_rule_topics": all_missing_topics})
    write_json(out_dir / "curator_output.json", curator_out)
    if args.emit_codex_update_plan or write_updated_codex:
        write_json(out_dir / "codex_update_plan.json", codex_update_plan)
        if validation_eval_logs:
            write_jsonl(out_dir / "validation_eval_logs.jsonl", validation_eval_logs)
            write_json(out_dir / "validation_cache_stats.json", validation_cache_stats)

    finished_at = utc_now_iso()
    elapsed_sec = max(0.0, time.time() - started_ts)
    avg_case_sec = elapsed_sec / len(cases) if cases else 0.0
    summary = {
        "started_at": started_at,
        "num_cases": len(generation_rows),
        "num_pending_cases_this_run": len(cases),
        "num_resumed_cases": len(resumed_case_ids),
        "codex_rule_count": len(selected_rules),
        "rule_bank_rule_count": len(rule_bank_rules),
        "num_missing_rule_topics": len(all_missing_topics),
        "num_unique_missing_rule_topics": len(set(all_missing_topics)),
        "num_topic_evidence_bundles": len(curator_out.get("topic_evidence_bundles", []) or []),
        "num_shadow_rule_drafts": len(curator_out.get("shadow_rule_drafts", []) or []),
        "num_suspicious_region_cases": len(suspicious_region_rows),
        "emit_codex_update_plan": bool(args.emit_codex_update_plan or write_updated_codex),
        "write_updated_codex": str(args.write_updated_codex or ""),
        "allow_shadow_promotion": bool(args.allow_shadow_promotion),
        "validation_stage1_cases": int(args.validation_stage1_cases),
        "validation_max_candidates": int(args.validation_max_candidates),
        "validation_min_gain_chexbert_all": float(args.validation_min_gain_chexbert_all),
        "validation_min_gain_radgraph": float(args.validation_min_gain_radgraph),
        "validation_min_gain_green": float(args.validation_min_gain_green),
        "validation_enable_green": bool(args.validation_enable_green),
        "validation_allow_flat": bool(args.validation_allow_flat),
        "validation_single_stage": bool(args.validation_single_stage),
        "max_new_active_rules_per_round": int(args.max_new_active_rules_per_round),
        "core_rule_limit": int(args.core_rule_limit),
        "case_specific_rule_limit": int(args.case_specific_rule_limit),
        "advisory_shadow_rule_limit": int(args.advisory_shadow_rule_limit),
        "rule_state_path": str(rule_state_path_resolved),
        "rule_state_summary": rule_state_summary,
        "validation_cache_stats": validation_cache_stats,
        "duration_seconds": round(elapsed_sec, 3),
        "avg_case_seconds": round(avg_case_sec, 3),
        "use_anatomy_proposer": bool(args.use_anatomy_proposer),
        "use_suspicious_region_proposer": bool(args.use_suspicious_region_proposer),
        "suspicious_region_top_k": int(args.suspicious_region_top_k),
        "suspicious_region_strict": bool(args.suspicious_region_strict),
        "suspicious_region_model": str(args.suspicious_region_model or ""),
        "region_top_k": int(args.region_top_k),
        "region_analyzer_mode": "disabled",
        "region_analyzer_model": "",
        "region_analyzer_workers": 0,
        "evidence_prompt_style": "disabled",
        "inject_evidence_into_prompt": False,
        "evidence_prompt_max_lines": 0,
        "disable_evidence_observation_gate": True,
        "disable_evidence_posthoc_guard": True,
        "generator_detector_tool_max_calls": 0,
        "use_region_aware_reflection": bool(args.use_region_aware_reflection),
        "output_dir": str(out_dir),
        "finished_at": finished_at,
    }
    write_json(out_dir / "summary.json", summary)

    if args.score:
        refs: List[str] = []
        hyps: List[str] = []
        dropped_invalid_ref = 0
        for s, r in zip(cases, generation_rows):
            ref = _normalize_text_for_metrics(s.ref_report)
            if _is_invalid_reference_report(ref):
                dropped_invalid_ref += 1
                continue
            refs.append(ref)
            hyps.append(_normalize_text_for_metrics(r.get("pred_report", "")))
        print(
            "[MACE-PROMPT-CHAIN][score-filter] "
            f"total={len(cases)} kept={len(refs)} dropped_invalid_ref={dropped_invalid_ref}"
        )
        score_res = _run_radeval_score(
            refs=refs,
            hyps=hyps,
            out_dir=out_dir,
            enable_radgraph=not bool(args.score_disable_radgraph),
            enable_green=bool(args.score_enable_green),
            run_combined=not bool(args.score_skip_combined),
            green_shards=int(args.score_green_shards),
            radgraph_shards=int(args.score_radgraph_shards),
        )
        score_out = Path(expand_cli_path(args.score_output)) if str(args.score_output or "").strip() else (out_dir / "score.json")
        write_json(score_out, score_res)
        if score_res.get("success"):
            print(f"[MACE-PROMPT-CHAIN] Score written: {score_out}")
            if isinstance(score_res.get("metrics", {}), dict):
                print(f"[MACE-PROMPT-CHAIN] Metrics: {score_res['metrics']}")
        else:
            print(f"[MACE-PROMPT-CHAIN][SCORE-ERROR] RadEval failed. details: {score_out}")

    print("[MACE-PROMPT-CHAIN] Completed.")
    print(f"[MACE-PROMPT-CHAIN] Cases: {len(cases)}")
    print(f"[MACE-PROMPT-CHAIN] Codex rules: {len(selected_rules)}")
    print(f"[MACE-PROMPT-CHAIN] Rule-bank rules: {len(rule_bank_rules)}")
    print(f"[MACE-PROMPT-CHAIN] Missing-rule topics: {len(all_missing_topics)}")
    if write_updated_codex:
        print(f"[MACE-PROMPT-CHAIN] Next codex written: {args.write_updated_codex}")
    print(f"[MACE-PROMPT-CHAIN] Output: {out_dir}")


if __name__ == "__main__":
    main()






