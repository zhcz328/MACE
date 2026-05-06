from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List

from mace.config import IterationConfig
from mace.curator import Curator
from mace.generator import ReportGenerator
from mace.codex_store import ClinicalCodexStore
from mace.reflector import Reflector
from mace.retriever import HybridRetriever
from mace.schema import CaseSample, utc_now_iso
from mace.utils import read_jsonl, write_json, write_jsonl
from mace.validator import RuleValidator


class MACEOrchestrator:
    def __init__(self, cfg: IterationConfig):
        self.cfg = cfg
        self.store = ClinicalCodexStore(cfg.codex_path)
        self.retriever = HybridRetriever(top_k=cfg.retriever_top_k)
        self.generator = ReportGenerator(cfg.generator)
        self.validator = RuleValidator()
        self.reflector = Reflector(cfg.reflector)
        self.curator = Curator(cfg.curator)

    def run_iteration(self) -> Dict:
        codex = self.store.load()
        rules = codex.rules
        active_rules = [r for r in rules if r.status == "active"]
        cases_raw = read_jsonl(self.cfg.cases_jsonl)
        cases = [CaseSample.from_dict(r) for r in cases_raw]

        traces: List[Dict] = []
        reflections: List[Dict] = []
        candidate_rules: List[Dict] = []
        summary = {
            "started_at": utc_now_iso(),
            "num_cases": len(cases),
            "num_rules_before": len(rules),
            "cause_counter": {},
        }

        for sample in cases:
            # Retrieve case-specific rules according to conditions/scope/history.
            retrieved = self.retriever.retrieve(sample.context, active_rules)
            pred_report, trace = self.generator.generate(sample, retrieved)
            val = self.validator.validate(pred_report, sample.context, retrieved)
            trace.validator_flags = val.flags

            refl = self.reflector.reflect(
                sample=sample,
                pred_report=pred_report,
                ref_report=sample.ref_report,
                retrieved_rules=[x.rule for x in retrieved],
                used_rule_ids=trace.used_rule_ids,
                validator=val,
            )

            traces.append(trace.to_dict())
            reflections.append(refl.to_dict())
            candidate_rules.extend(refl.candidate_rules)
            summary["cause_counter"][refl.cause] = summary["cause_counter"].get(refl.cause, 0) + 1

            # feedback existing rule evidence
            for row in retrieved:
                row.rule.evidence.support += 1
                if refl.cause == "no_major_error":
                    row.rule.evidence.success += 1
                else:
                    row.rule.evidence.failure += 1

        new_rules, cur_stats = self.curator.merge_rules(rules, candidate_rules)

        if self.cfg.update_codex:
            old_v = codex.version.lstrip("v") or "0"
            next_v = f"v{int(old_v) + 1}"
            codex.version = next_v
            codex.rules = new_rules
            self.store.save(codex)

        out = self.cfg.output_dir
        out.mkdir(parents=True, exist_ok=True)
        write_jsonl(out / "generation_traces.jsonl", traces)
        write_jsonl(out / "reflections.jsonl", reflections)
        write_jsonl(out / "candidate_rules.jsonl", candidate_rules)

        summary.update(
            {
                "num_candidate_rules": len(candidate_rules),
                "curator_stats": asdict(cur_stats),
                "num_rules_after": len(new_rules),
                "finished_at": utc_now_iso(),
                "codex_path": str(self.cfg.codex_path),
                "codex_updated": self.cfg.update_codex,
            }
        )
        write_json(out / "iteration_summary.json", summary)
        return summary




