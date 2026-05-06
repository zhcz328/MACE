from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional


RuleType = Literal[
    "anatomy_description_rule",
    "error_correction_rule",
    "consistency_constraint",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass
class RuleInstruction:
    do: List[str] = field(default_factory=list)
    dont: List[str] = field(default_factory=list)
    template_hint: str = ""

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "RuleInstruction":
        if not isinstance(data, dict):
            return RuleInstruction()
        do_val = data.get("do", [])
        dont_val = data.get("dont", [])
        # Backward compatibility for lightweight rule MIMIC-CXR using instruction.summary
        summary = str(data.get("summary", "")).strip()
        if isinstance(do_val, str):
            do_val = [do_val] if do_val.strip() else []
        if isinstance(dont_val, str):
            dont_val = [dont_val] if dont_val.strip() else []
        if not isinstance(do_val, list):
            do_val = []
        if not isinstance(dont_val, list):
            dont_val = []

        template_hint = str(data.get("template_hint", "")).strip()
        if summary:
            if not do_val:
                do_val = [summary]
            if not template_hint:
                template_hint = summary
        return RuleInstruction(
            do=[str(x) for x in do_val if str(x).strip()],
            dont=[str(x) for x in dont_val if str(x).strip()],
            template_hint=template_hint,
        )


@dataclass
class RuleEvidence:
    created_from_cases: List[str] = field(default_factory=list)
    support: int = 0
    success: int = 0
    failure: int = 0
    noncompliance_count: int = 0
    priority_boost_count: int = 0


@dataclass
class RuleScore:
    confidence: float = 0.5
    impact_delta_f1: float = 0.0
    hallucination_reduction: float = 0.0


@dataclass
class RuleLifecycle:
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    expires_at: Optional[str] = None
    owner: str = "mace_curator_v1"


@dataclass
class Rule:
    rule_id: str
    rule_type: RuleType
    subtype: str
    title: str
    priority: float
    status: Literal["active", "shadow", "deprecated"] = "active"
    version: int = 1
    scope: Dict[str, Any] = field(default_factory=dict)
    conditions: Dict[str, Any] = field(default_factory=dict)
    instruction: RuleInstruction = field(default_factory=RuleInstruction)
    error_patterns: List[str] = field(default_factory=list)
    evidence: RuleEvidence = field(default_factory=RuleEvidence)
    score: RuleScore = field(default_factory=RuleScore)
    lifecycle: RuleLifecycle = field(default_factory=RuleLifecycle)
    noncompliance_count: int = 0
    needs_strengthening: bool = False
    needs_clarification: bool = False
    priority_boost_count: int = 0

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "Rule":
        return Rule(
            rule_id=data["rule_id"],
            rule_type=data["rule_type"],
            subtype=data.get("subtype", ""),
            title=data.get("title", ""),
            priority=float(data.get("priority", 0.5)),
            status=data.get("status", "active"),
            version=int(data.get("version", 1)),
            scope=data.get("scope", {}),
            conditions=data.get("conditions", {}),
            instruction=RuleInstruction.from_dict(data.get("instruction", {})),
            error_patterns=data.get("error_patterns", []),
            evidence=RuleEvidence(**data.get("evidence", {})),
            score=RuleScore(**data.get("score", {})),
            lifecycle=RuleLifecycle(**data.get("lifecycle", {})),
            noncompliance_count=int(data.get("noncompliance_count", 0) or 0),
            needs_strengthening=bool(data.get("needs_strengthening", False)),
            needs_clarification=bool(data.get("needs_clarification", False)),
            priority_boost_count=int(data.get("priority_boost_count", 0) or 0),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CaseContext:
    case_id: str
    image_path: str = ""
    segmentation_paths: List[str] = field(default_factory=list)
    visible_regions: List[str] = field(default_factory=list)
    finding_candidates: List[str] = field(default_factory=list)
    view_position: str = "PA"
    quality_flags: List[str] = field(default_factory=list)
    has_prior: bool = False
    device_present: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "CaseContext":
        return CaseContext(
            case_id=data["case_id"],
            image_path=data.get("image_path", ""),
            segmentation_paths=data.get("segmentation_paths", []),
            visible_regions=data.get("visible_regions", []),
            finding_candidates=data.get("finding_candidates", []),
            view_position=data.get("view_position", "PA"),
            quality_flags=data.get("quality_flags", []),
            has_prior=bool(data.get("has_prior", False)),
            device_present=bool(data.get("device_present", False)),
            extra=data.get("extra", {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CaseSample:
    case_id: str
    context: CaseContext
    ref_report: str = ""
    image_path: str = ""
    structured_input: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "CaseSample":
        return CaseSample(
            case_id=data["case_id"],
            context=CaseContext.from_dict(data["context"]),
            ref_report=data.get("ref_report", ""),
            image_path=data.get("image_path", ""),
            structured_input=data.get("structured_input", {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["context"] = self.context.to_dict()
        return payload


@dataclass
class GenerationTrace:
    case_id: str
    used_rule_ids: List[str]
    retrieved_rule_ids: List[str]
    prompt_snapshot: str
    output_report: str
    report_facts: List[Dict[str, Any]] = field(default_factory=list)
    validator_flags: List[str] = field(default_factory=list)
    token_usage: Dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReportFact:
    anatomy: str
    observation: str
    assertion: Literal["present", "absent", "uncertain"] = "present"
    certainty: Literal["high", "medium", "low"] = "high"
    source_section: Literal["findings", "impression", "unknown"] = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ErrorSummary:
    clinical_mismatch: int = 0
    reporting_preference: int = 0
    non_actionable_difference: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReflectionRecord:
    case_id: str
    cause: Literal[
        "missing_rule",
        "retrieval_miss",
        "bad_rule",
        "generation_noncompliance",
        "no_major_error",
    ]
    errors: List[str] = field(default_factory=list)
    violated_rule_ids: List[str] = field(default_factory=list)
    error_summary: Dict[str, int] = field(default_factory=dict)
    fact_differences: List[Dict[str, Any]] = field(default_factory=list)
    failure_mechanisms: List[str] = field(default_factory=list)
    candidate_rules: List[Dict[str, Any]] = field(default_factory=list)
    has_relevant_existing_rule: bool = False
    matched_rule_ids: List[str] = field(default_factory=list)
    matched_rule_texts: List[str] = field(default_factory=list)
    matched_rule_source: Optional[str] = None
    rule_bank_covered_but_not_in_codex: bool = False
    rule_issue_type: Optional[str] = None
    rule_failure_mode: Optional[str] = None
    suggested_rule_action: Optional[str] = None
    visual_grounding: Optional[str] = None
    visual_confidence: Optional[str] = None
    visual_primary_observation: Optional[str] = None
    adjudication_source: Optional[str] = None
    rule_match_layer: Optional[str] = None
    attribution_mode: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceRegion:
    region_id: str
    view_id: str
    source: str
    region_type: str
    anatomical_tag: str
    bbox: List[float]
    score: float
    laterality: Optional[str] = None
    priority: float = 0.0
    image_path: Optional[str] = None
    crop_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "EvidenceRegion":
        return EvidenceRegion(
            region_id=str(data.get("region_id", "")),
            view_id=str(data.get("view_id", "")),
            source=str(data.get("source", "faster_rcnn")),
            region_type=str(data.get("region_type", "anatomy")),
            anatomical_tag=str(data.get("anatomical_tag", "")),
            bbox=[float(x) for x in data.get("bbox", [])[:4]],
            score=float(data.get("score", 0.0)),
            laterality=(str(data.get("laterality", "")).strip() or None),
            priority=float(data.get("priority", 0.0)),
            image_path=str(data.get("image_path", "")).strip() or None,
            crop_path=str(data.get("crop_path", "")).strip() or None,
            metadata=data.get("metadata", {}) if isinstance(data.get("metadata", {}), dict) else {},
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RegionObservation:
    region_id: str
    anatomical_tag: str
    observation: str
    suspected_findings: List[str]
    negative_findings: List[str]
    confidence: float
    supports_normality: bool
    raw_model_output: str
    uncertainty: float = 1.0
    evidence_strength: str = "weak"
    laterality_cue: str = ""
    location_cue: str = ""
    debug_info: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "RegionObservation":
        return RegionObservation(
            region_id=str(data.get("region_id", "")),
            anatomical_tag=str(data.get("anatomical_tag", "")),
            observation=str(data.get("observation", "")),
            suspected_findings=[str(x) for x in data.get("suspected_findings", []) if str(x).strip()],
            negative_findings=[str(x) for x in data.get("negative_findings", []) if str(x).strip()],
            confidence=float(data.get("confidence", 0.0)),
            supports_normality=bool(data.get("supports_normality", False)),
            raw_model_output=str(data.get("raw_model_output", "")),
            uncertainty=float(data.get("uncertainty", 1.0)),
            evidence_strength=str(data.get("evidence_strength", "weak")).strip() or "weak",
            laterality_cue=str(data.get("laterality_cue", "")).strip(),
            location_cue=str(data.get("location_cue", "")).strip(),
            debug_info=data.get("debug_info", {}) if isinstance(data.get("debug_info", {}), dict) else {},
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
