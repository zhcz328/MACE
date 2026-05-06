from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

from mace.schema import EvidenceRegion, Rule, utc_now_iso
from mace.utils import read_json, write_json


REGION_FAMILY_ORDER: List[str] = [
    "left_apex",
    "right_apex",
    "left_upper_lung",
    "right_upper_lung",
    "left_lower_lung",
    "right_lower_lung",
    "left_cpa",
    "right_cpa",
    "general",
]


def normalize_region_family(region_family: str) -> str:
    rf = str(region_family or "").strip().lower()
    return rf if rf in set(REGION_FAMILY_ORDER) else "general"


def _infer_region_family_from_text(text: str) -> str:
    t = str(text or "").strip().lower()
    if not t:
        return "general"
    if any(x in t for x in ("left cpa", "left_costophrenic", "left costophrenic", "left pleural", "left effusion")):
        return "left_cpa"
    if any(x in t for x in ("right cpa", "right_costophrenic", "right costophrenic", "right pleural", "right effusion")):
        return "right_cpa"
    if any(x in t for x in ("left apex", "apical left", "left apical", "left pneumothorax", "left apical")):
        return "left_apex"
    if any(x in t for x in ("right apex", "apical right", "right apical", "right pneumothorax", "right apical")):
        return "right_apex"
    if any(x in t for x in ("left upper", "left upper lung", "left upper zone", "left upper lobe")):
        return "left_upper_lung"
    if any(x in t for x in ("right upper", "right upper lung", "right upper zone", "right upper lobe")):
        return "right_upper_lung"
    if any(
        x in t
        for x in (
            "left lower",
            "left lower lung",
            "left lower lobe",
            "left basilar",
            "left base",
            "left retrocardiac",
        )
    ):
        return "left_lower_lung"
    if any(
        x in t
        for x in (
            "right lower",
            "right lower lung",
            "right lower lobe",
            "right basilar",
            "right base",
        )
    ):
        return "right_lower_lung"
    if any(x in t for x in ("pleural", "effusion", "costophrenic", "cpa")):
        return "general"
    if any(x in t for x in ("lower lung", "bibasal", "basilar", "retrocardiac", "lower lobe")):
        return "general"
    if any(x in t for x in ("apex", "apical", "upper zone")):
        return "general"
    return "general"


def infer_rule_region_family(rule_like: Rule | Dict[str, Any]) -> str:
    if isinstance(rule_like, Rule):
        explicit = normalize_region_family(getattr(rule_like, "region_family", "general"))
        if explicit != "general":
            return explicit
        text = " ".join(
            [
                str(rule_like.subtype or ""),
                str(rule_like.title or ""),
                " ".join([str(x) for x in (rule_like.error_patterns or [])]),
            ]
        )
        return _infer_region_family_from_text(text)
    if isinstance(rule_like, dict):
        explicit = normalize_region_family(str(rule_like.get("region_family", "general")))
        if explicit != "general":
            return explicit
        instr = rule_like.get("instruction", {}) if isinstance(rule_like.get("instruction", {}), dict) else {}
        text = " ".join(
            [
                str(rule_like.get("topic", "")),
                str(rule_like.get("subtype", "")),
                str(rule_like.get("title", "")),
                " ".join([str(x) for x in (rule_like.get("error_patterns", []) or [])]),
                str(instr.get("summary", instr.get("template_hint", ""))),
            ]
        )
        return _infer_region_family_from_text(text)
    return "general"


def build_region_codex_from_rules(rules: List[Rule]) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = {k: {"rules": []} for k in REGION_FAMILY_ORDER}
    for rule in rules or []:
        if not isinstance(rule, Rule):
            continue
        rf = infer_rule_region_family(rule)
        rule_dict = rule.to_dict()
        rule_dict["region_family"] = rf
        grouped.setdefault(rf, {"rules": []})
        grouped[rf]["rules"].append(rule_dict)
    return grouped


def _region_aliases_for_family() -> Dict[str, List[str]]:
    return {
        "left_apex": ["left_apex", "left_lung_apex", "left_apical", "left_apical_pleura"],
        "right_apex": ["right_apex", "right_lung_apex", "right_apical", "right_apical_pleura"],
        "left_upper_lung": ["left_upper_lung", "left_upper_zone", "left_upper_lobe", "left_upper"],
        "right_upper_lung": ["right_upper_lung", "right_upper_zone", "right_upper_lobe", "right_upper"],
        "left_lower_lung": ["left_lower_lung", "left_lower_zone", "left_lower_lobe", "left_basilar", "left_base"],
        "right_lower_lung": ["right_lower_lung", "right_lower_zone", "right_lower_lobe", "right_basilar", "right_base"],
        "left_cpa": ["left_cpa", "left_costophrenic", "left_costophrenic_angle", "left_pleural"],
        "right_cpa": ["right_cpa", "right_costophrenic", "right_costophrenic_angle", "right_pleural"],
    }


def _region_bbox_from_row(row: EvidenceRegion | Dict[str, Any]) -> List[int] | None:
    if isinstance(row, EvidenceRegion):
        if len(row.bbox) == 4:
            try:
                return [int(row.bbox[0]), int(row.bbox[1]), int(row.bbox[2]), int(row.bbox[3])]
            except Exception:
                return None
        return None
    if isinstance(row, dict):
        bbox = row.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            try:
                return [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]
            except Exception:
                return None
        keys = ("x1", "y1", "x2", "y2")
        if all(k in row for k in keys):
            try:
                return [int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])]
            except Exception:
                return None
    return None


def build_case_region_codex(codex: "ClinicalCodex", evidence_regions: List[EvidenceRegion] | List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    base = dict(codex.region_codex or {})
    if not base:
        base = build_region_codex_from_rules(list(codex.rules or []))
    out: Dict[str, Dict[str, Any]] = {}
    aliases = _region_aliases_for_family()
    best_by_family: Dict[str, Dict[str, Any]] = {}
    for region in evidence_regions or []:
        if isinstance(region, EvidenceRegion):
            tag = str(region.anatomical_tag or "").strip().lower()
            score = float(region.priority if region.priority is not None else region.score)
            row = {"score": score, "bbox": _region_bbox_from_row(region)}
        elif isinstance(region, dict):
            tag = str(region.get("anatomical_tag", "") or region.get("tag", "") or "").strip().lower()
            score = float(region.get("priority", region.get("score", 0.0)) or 0.0)
            row = {"score": score, "bbox": _region_bbox_from_row(region)}
        else:
            continue
        if not tag or row["bbox"] is None:
            continue
        for fam, fam_aliases in aliases.items():
            if tag in fam_aliases:
                prev = best_by_family.get(fam)
                if prev is None or score >= float(prev.get("score", float("-inf"))):
                    best_by_family[fam] = {"score": float(score), "bbox": list(row["bbox"])}
    for fam in REGION_FAMILY_ORDER:
        fam_rules = list(((base.get(fam, {}) if isinstance(base.get(fam, {}), dict) else {}).get("rules", [])) or [])
        out[fam] = {
            "bbox": (best_by_family.get(fam, {}) or {}).get("bbox"),
            "rules": fam_rules,
        }
    return out


@dataclass
class ClinicalCodex:
    version: str
    meta: Dict[str, str]
    rules: List[Rule]
    region_codex: Dict[str, Dict[str, List[Dict[str, Any]]]] = field(default_factory=dict)

    @staticmethod
    def from_dict(data: Dict) -> "ClinicalCodex":
        rules = [Rule.from_dict(r) for r in data.get("rules", [])]
        return ClinicalCodex(
            version=data.get("version", "v0"),
            meta=data.get("meta", {}),
            rules=rules,
            region_codex=data.get("region_codex", {}) if isinstance(data.get("region_codex", {}), dict) else {},
        )

    def to_dict(self) -> Dict:
        # region_codex is derived from rules; always rebuild at serialization
        # to prevent stale cached region grouping from diverging from latest rules.
        region_codex = build_region_codex_from_rules(self.rules)
        return {
            "version": self.version,
            "meta": self.meta,
            "rules": [r.to_dict() for r in self.rules],
            "region_codex": region_codex,
        }


class ClinicalCodexStore:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> ClinicalCodex:
        if not self.path.exists():
            return ClinicalCodex(version="v0", meta={"created_at": utc_now_iso()}, rules=[])
        return ClinicalCodex.from_dict(read_json(self.path))

    def save(self, codex: ClinicalCodex) -> None:
        codex.meta["updated_at"] = utc_now_iso()
        write_json(self.path, codex.to_dict())

    @staticmethod
    def index_rules(rules: List[Rule]) -> Dict[str, Rule]:
        return {r.rule_id: r for r in rules}

    @staticmethod
    def split_active_shadow(rules: List[Rule]) -> Tuple[List[Rule], List[Rule]]:
        active = [r for r in rules if r.status == "active"]
        shadow = [r for r in rules if r.status == "shadow"]
        return active, shadow


# Backward-compatible aliases. Legacy implementation names are kept so older
# call sites still work after the public rename to Clinical Codex terminology.
Playbook = ClinicalCodex
ClinicalCodexStore = ClinicalCodexStore


