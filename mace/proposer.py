from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from mace.api_client import call_chat_completions
from mace.schema import CaseSample, EvidenceRegion
from mace.utils import parse_json_object, read_jsonl


REGION_BASE_PRIORITY: Dict[str, float] = {
    "right_cpa": 0.95,
    "left_cpa": 0.95,
    "right_lower_lung": 0.90,
    "left_lower_lung": 0.90,
    "cardiac_silhouette": 0.85,
    "mediastinum": 0.75,
}

THORACIC_EVIDENCE_TAGS = {
    "left_cpa",
    "right_cpa",
    "left_lung",
    "right_lung",
    "left_lower_lung",
    "right_lower_lung",
    "left_upper_lung",
    "right_upper_lung",
    "left_mid_lung",
    "right_mid_lung",
    "cardiac_silhouette",
    "mediastinum",
}

SUSPICIOUS_REGION_TAGS = {
    "left_lung",
    "right_lung",
    "left_upper_lung",
    "right_upper_lung",
    "left_mid_lung",
    "right_mid_lung",
    "left_lower_lung",
    "right_lower_lung",
    "left_cpa",
    "right_cpa",
    "cardiac_silhouette",
    "mediastinum",
}


@dataclass
class FasterRCNNProposerConfig:
    detector_checkpoint: str = ""
    detector_config: str = ""
    detector_output_jsonl: str = ""
    top_k: int = 8
    bbox_expand_ratio: float = 0.08
    save_region_crops: bool = True
    min_score: float = 0.05
    source_name: str = "faster_rcnn"
    score_weight: float = 0.7
    priority_weight: float = 0.3
    label_map: Dict[str, str] = field(default_factory=dict)


@dataclass
class SuspiciousRegionProposerConfig:
    api_base: str = ""
    api_key: str = ""
    model_name: str = "gpt-4o-mini"
    timeout: int = 180
    retries: int = 1
    temperature: float = 0.0
    max_tokens: int = 400
    top_k: int = 3


def _safe_case_id(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(text))


def _guess_laterality(tag: str) -> Optional[str]:
    t = str(tag or "").lower()
    if "left" in t:
        return "left"
    if "right" in t:
        return "right"
    return None


def _normalize_tag(raw_tag: str) -> str:
    tag = str(raw_tag or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "left_costophrenic_angle": "left_cpa",
        "right_costophrenic_angle": "right_cpa",
        "left_lower_lung_zone": "left_lower_lung",
        "right_lower_lung_zone": "right_lower_lung",
        "left_upper_lung_zone": "left_upper_lung",
        "right_upper_lung_zone": "right_upper_lung",
        "left_mid_lung_zone": "left_mid_lung",
        "right_mid_lung_zone": "right_mid_lung",
    }
    return aliases.get(tag, tag)


def _normalize_suspicious_region_tag(text: str) -> str:
    t = re.sub(r"[^a-z0-9]+", "_", str(text or "").strip().lower()).strip("_")
    aliases = {
        "left_pleural": "left_cpa",
        "right_pleural": "right_cpa",
        "left_pleural_region": "left_cpa",
        "right_pleural_region": "right_cpa",
        "left_pleural_space": "left_cpa",
        "right_pleural_space": "right_cpa",
        "left_costophrenic": "left_cpa",
        "right_costophrenic": "right_cpa",
        "left_costophrenic_angle": "left_cpa",
        "right_costophrenic_angle": "right_cpa",
        "heart": "cardiac_silhouette",
        "cardiac": "cardiac_silhouette",
        "cardiomediastinal": "cardiac_silhouette",
        "mediastinal": "mediastinum",
        "left_middle_lung": "left_mid_lung",
        "right_middle_lung": "right_mid_lung",
        "left_midlung": "left_mid_lung",
        "right_midlung": "right_mid_lung",
    }
    t = aliases.get(t, t)
    return t if t in SUSPICIOUS_REGION_TAGS else ""


def _expand_suspicious_tag(tag: str) -> set[str]:
    t = _normalize_suspicious_region_tag(tag)
    if not t:
        return set()
    if t == "left_lung":
        return {"left_lung", "left_upper_lung", "left_mid_lung", "left_lower_lung"}
    if t == "right_lung":
        return {"right_lung", "right_upper_lung", "right_mid_lung", "right_lower_lung"}
    return {t}


def _match_suspicious_tag(candidate_tag: str, suspicious_tags: List[str]) -> bool:
    c = _normalize_tag(candidate_tag)
    if not c:
        return False
    for raw in suspicious_tags or []:
        expanded = _expand_suspicious_tag(raw)
        if not expanded:
            continue
        if c in expanded:
            return True
        if c in {"left_upper_lung", "left_mid_lung", "left_lower_lung"} and "left_lung" in expanded:
            return True
        if c in {"right_upper_lung", "right_mid_lung", "right_lower_lung"} and "right_lung" in expanded:
            return True
    return False


def _parse_json_array(text: str) -> List[Any]:
    s = str(text or "").strip()
    if not s:
        raise ValueError("Empty response")
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        arr = json.loads(s)
        if isinstance(arr, list):
            return arr
    except Exception:
        pass
    start = s.find("[")
    end = s.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("No JSON array found in response")
    arr = json.loads(s[start : end + 1])
    if not isinstance(arr, list):
        raise ValueError("Top-level JSON must be an array")
    return arr


def _extract_suspicious_rows_from_text(text: str, top_k: int) -> List[Dict[str, Any]]:
    # Regex fallback when model returns loose plain text instead of JSON.
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    low = str(text or "").lower()
    tag_candidates = sorted(SUSPICIOUS_REGION_TAGS, key=len, reverse=True)
    for tag in tag_candidates:
        if len(out) >= max(1, int(top_k)):
            break
        if tag in seen:
            continue
        if tag in low:
            seen.add(tag)
            out.append(
                {
                    "anatomical_tag": tag,
                    "suspected_abnormality": "",
                    "confidence": "medium",
                    "evidence_span": "",
                    "raw_region": tag,
                }
            )
    return out


def _expand_and_clip_bbox(bbox: List[float], width: int, height: int, ratio: float) -> List[float]:
    x1, y1, x2, y2 = [float(x) for x in bbox[:4]]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    dx = w * max(0.0, ratio)
    dy = h * max(0.0, ratio)
    nx1 = max(0.0, x1 - dx)
    ny1 = max(0.0, y1 - dy)
    nx2 = min(float(width), x2 + dx)
    ny2 = min(float(height), y2 + dy)
    if nx2 <= nx1:
        nx2 = min(float(width), nx1 + 1.0)
    if ny2 <= ny1:
        ny2 = min(float(height), ny1 + 1.0)
    return [nx1, ny1, nx2, ny2]


def _compute_priority(score: float, anatomical_tag: str, cfg: FasterRCNNProposerConfig) -> float:
    base = REGION_BASE_PRIORITY.get(anatomical_tag, 0.6)
    return cfg.score_weight * float(score) + cfg.priority_weight * float(base)


def _ensure_coverage(candidates: List[EvidenceRegion], top_k: int) -> List[EvidenceRegion]:
    filtered = [row for row in candidates if row.anatomical_tag in THORACIC_EVIDENCE_TAGS]
    if not filtered:
        # Fallback: keep detector top-k even when tags are not normalized into thoracic allowlist.
        # This prevents full collapse to empty evidence_regions when label-map/tag mapping is sparse.
        return sorted(candidates, key=lambda x: x.priority, reverse=True)[: max(1, int(top_k))]
    sorted_rows = sorted(filtered, key=lambda x: x.priority, reverse=True)
    picked: List[EvidenceRegion] = []
    used_ids = set()

    def _pick_first_match(fn) -> None:
        for row in sorted_rows:
            if row.region_id in used_ids:
                continue
            if fn(row):
                picked.append(row)
                used_ids.add(row.region_id)
                return

    # Keep critical evidence zones whenever available.
    _pick_first_match(lambda r: r.anatomical_tag == "left_cpa")
    _pick_first_match(lambda r: r.anatomical_tag == "right_cpa")
    _pick_first_match(lambda r: r.anatomical_tag == "cardiac_silhouette")
    _pick_first_match(lambda r: r.laterality == "left" and "lung" in r.anatomical_tag)
    _pick_first_match(lambda r: r.laterality == "right" and "lung" in r.anatomical_tag)

    for row in sorted_rows:
        if len(picked) >= top_k:
            break
        if row.region_id in used_ids:
            continue
        picked.append(row)
        used_ids.add(row.region_id)
    return picked[:top_k]


class SuspiciousRegionProposer:
    def __init__(self, cfg: SuspiciousRegionProposerConfig):
        self.cfg = cfg

    @staticmethod
    def _sanitize_region_rows(rows: List[Any], top_k: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen_tags: set[str] = set()
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            region_raw = str(row.get("region", "") or row.get("location", "")).strip()
            tag = _normalize_suspicious_region_tag(region_raw)
            if not tag:
                # Try reconstructing location from coarse fields.
                side = str(row.get("laterality", "")).strip().lower()
                zone = str(row.get("zone", "")).strip().lower()
                if side in {"left", "right"} and zone in {"upper", "middle", "lower"}:
                    zone_map = {"upper": "upper", "middle": "mid", "lower": "lower"}
                    tag = f"{side}_{zone_map[zone]}_lung"
                elif side in {"left", "right"} and "pleural" in zone:
                    tag = f"{side}_cpa"
                elif "cardiac" in zone:
                    tag = "cardiac_silhouette"
                elif "mediast" in zone:
                    tag = "mediastinum"
                tag = _normalize_suspicious_region_tag(tag)
            if not tag or tag in seen_tags:
                continue
            seen_tags.add(tag)
            abnormality = str(row.get("suspected_abnormality", "") or row.get("abnormality", "")).strip()
            conf = str(row.get("confidence", "")).strip().lower()
            if conf not in {"low", "medium", "high"}:
                conf = "medium"
            evidence = str(row.get("evidence_span", "") or row.get("evidence", "")).strip()
            out.append(
                {
                    "anatomical_tag": tag,
                    "suspected_abnormality": abnormality,
                    "confidence": conf,
                    "evidence_span": evidence,
                    "raw_region": region_raw,
                }
            )
            if len(out) >= max(1, int(top_k)):
                break
        return out

    def propose(self, sample: CaseSample) -> List[Dict[str, Any]]:
        image_path = str(sample.image_path or sample.context.image_path or "").strip()
        if not image_path:
            return []
        if not Path(image_path).exists():
            return []
        response_schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "suspicious_region_candidates",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "suspicious_regions": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "region": {"type": "string"},
                                    "suspected_abnormality": {"type": "string"},
                                    "confidence": {"type": "string"},
                                    "evidence_span": {"type": "string"},
                                },
                                "required": ["region", "suspected_abnormality", "confidence", "evidence_span"],
                            },
                        }
                    },
                    "required": ["suspicious_regions"],
                },
            },
        }
        prompt = (
            "You are a thoracic radiology suspicious-region proposer.\n"
            "Identify up to top-k regions likely to contain abnormalities in this chest X-ray.\n"
            "If no likely abnormal region is visible, return an empty list.\n"
            "Only use these region values:\n"
            "left_upper_lung, right_upper_lung, left_mid_lung, right_mid_lung, "
            "left_lower_lung, right_lower_lung, left_cpa, right_cpa, cardiac_silhouette, mediastinum.\n"
            "Do not list normal-only regions.\n"
            "Return strict JSON only."
        )
        user_payload = {
            "case_id": sample.case_id,
            "view_position": sample.context.view_position,
            "top_k": int(max(1, self.cfg.top_k)),
        }
        content: List[Dict[str, Any]] = [
            {"type": "text", "text": json.dumps(user_payload, ensure_ascii=False)},
            {"type": "image_url", "image_url": {"url": image_path}},
        ]
        payload = {
            "model": self.cfg.model_name,
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": content}],
            "response_format": response_schema,
            "temperature": float(self.cfg.temperature),
            "max_tokens": int(self.cfg.max_tokens),
            "stream": False,
        }
        try:
            raw, _ = call_chat_completions(
                api_base=self.cfg.api_base,
                api_key=self.cfg.api_key,
                payload=payload,
                timeout=int(self.cfg.timeout),
                retries=int(self.cfg.retries),
                backoff_seconds=1.0,
                caller="Suspicious Region Proposer API",
            )
        except Exception as exc:
            msg = str(exc).lower()
            if "response_format" not in msg and "json_schema" not in msg and "schema" not in msg:
                print(f"[MACE-SUSPICIOUS-PROPOSER][WARN] case={sample.case_id} api failed: {exc}")
                return []
            fallback_payload = dict(payload)
            fallback_payload.pop("response_format", None)
            try:
                raw, _ = call_chat_completions(
                    api_base=self.cfg.api_base,
                    api_key=self.cfg.api_key,
                    payload=fallback_payload,
                    timeout=int(self.cfg.timeout),
                    retries=0,
                    backoff_seconds=1.0,
                    caller="Suspicious Region Proposer API Fallback",
                )
            except Exception as fallback_exc:
                print(f"[MACE-SUSPICIOUS-PROPOSER][WARN] case={sample.case_id} fallback failed: {fallback_exc}")
                return []
        top_k = int(max(1, self.cfg.top_k))
        parse_errors: List[str] = []
        try:
            obj = parse_json_object(raw)
            rows = obj.get("suspicious_regions", []) if isinstance(obj, dict) else []
            if not isinstance(rows, list):
                rows = []
            clean = self._sanitize_region_rows(rows=rows, top_k=top_k)
            if clean:
                return clean
        except Exception as exc:
            parse_errors.append(f"json_object_parse_failed:{type(exc).__name__}:{exc}")
        try:
            rows = _parse_json_array(raw)
            clean = self._sanitize_region_rows(rows=rows, top_k=top_k)
            if clean:
                return clean
        except Exception as exc:
            parse_errors.append(f"json_array_parse_failed:{type(exc).__name__}:{exc}")
        salvage = _extract_suspicious_rows_from_text(raw, top_k=top_k)
        if salvage:
            print(
                f"[MACE-SUSPICIOUS-PROPOSER][WARN] case={sample.case_id} "
                "non_json_response_salvaged_by_keyword_fallback"
            )
            return salvage
        preview = " ".join(str(raw or "").split())
        if len(preview) > 600:
            preview = preview[:600] + "..."
        print(
            f"[MACE-SUSPICIOUS-PROPOSER][WARN] case={sample.case_id} parse failed: "
            "No JSON object/array found and no fallback tag matched. "
            f"raw_preview={preview} parse_errors={'; '.join(parse_errors) if parse_errors else 'none'}"
        )
        return []


class FasterRCNNEvidenceProposer:
    def __init__(self, cfg: FasterRCNNProposerConfig):
        self.cfg = cfg
        self._index: Dict[str, Dict[str, Any]] = {}
        self._load_detector_artifacts()

    def _load_detector_artifacts(self) -> None:
        if self.cfg.detector_output_jsonl:
            rows = read_jsonl(Path(self.cfg.detector_output_jsonl))
            self._index = {str(r.get("case_id", "")).strip(): r for r in rows if str(r.get("case_id", "")).strip()}

        if self.cfg.detector_config:
            p = Path(self.cfg.detector_config)
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                label_map = data.get("label_map", {})
                if isinstance(label_map, dict):
                    self.cfg.label_map = {str(k): str(v) for k, v in label_map.items()}

    def _resolve_detections(self, sample: CaseSample) -> List[Dict[str, Any]]:
        row = self._index.get(sample.case_id, {})
        dets = row.get("detections", [])
        if isinstance(dets, list) and dets:
            return [x for x in dets if isinstance(x, dict)]
        # Accept a single detection row style.
        if all(k in row for k in ("bbox", "score")):
            return [row]
        return []

    def propose(
        self,
        sample: CaseSample,
        output_dir: Path,
        top_k: Optional[int] = None,
        suspected_anatomical_tags: Optional[List[str]] = None,
        suspicious_strict: bool = False,
    ) -> List[EvidenceRegion]:
        image_path = str(sample.image_path or sample.context.image_path or "").strip()
        if not image_path:
            return []
        img_file = Path(image_path)
        if not img_file.exists():
            return []

        detections = self._resolve_detections(sample)
        if not detections:
            return []

        with Image.open(img_file) as im:
            width, height = im.size
            candidates: List[EvidenceRegion] = []
            for idx, det in enumerate(detections, start=1):
                score = float(det.get("score", 0.0))
                if score < self.cfg.min_score:
                    continue
                bbox = det.get("bbox", [])
                if not isinstance(bbox, list) or len(bbox) < 4:
                    continue
                raw_tag = str(det.get("anatomical_tag", "")).strip()
                if not raw_tag:
                    lbl = det.get("label", det.get("label_id", ""))
                    raw_tag = self.cfg.label_map.get(str(lbl), str(lbl))
                tag = _normalize_tag(raw_tag)
                region_id = str(det.get("region_id", "")).strip() or f"R{idx:03d}_{uuid.uuid4().hex[:6]}"
                expanded_bbox = _expand_and_clip_bbox(bbox, width=width, height=height, ratio=self.cfg.bbox_expand_ratio)
                priority = _compute_priority(score=score, anatomical_tag=tag, cfg=self.cfg)

                row = EvidenceRegion(
                    region_id=region_id,
                    view_id=str(sample.context.view_position or "unknown"),
                    source=self.cfg.source_name,
                    region_type="anatomy",
                    anatomical_tag=tag,
                    bbox=expanded_bbox,
                    score=score,
                    laterality=_guess_laterality(tag),
                    priority=priority,
                    image_path=image_path,
                    crop_path=None,
                    metadata={
                        "detector_label": det.get("label", det.get("label_id", "")),
                        "detector_raw_bbox": bbox,
                    },
                )
                candidates.append(row)

            candidate_pool = list(candidates)
            if suspected_anatomical_tags is not None:
                matched = [c for c in candidate_pool if _match_suspicious_tag(c.anatomical_tag, suspected_anatomical_tags)]
                if matched:
                    candidate_pool = matched
                elif bool(suspicious_strict):
                    return []

            chosen = _ensure_coverage(candidate_pool, top_k=(int(top_k) if top_k is not None else int(self.cfg.top_k)))
            if self.cfg.save_region_crops:
                crop_root = output_dir / "region_crops" / _safe_case_id(sample.case_id)
                crop_root.mkdir(parents=True, exist_ok=True)
                for row in chosen:
                    x1, y1, x2, y2 = row.bbox
                    crop = im.crop((int(x1), int(y1), int(x2), int(y2)))
                    crop_name = f"{row.region_id}_{row.anatomical_tag}.jpg"
                    crop_path = crop_root / crop_name
                    crop.save(crop_path)
                    row.crop_path = str(crop_path)
            return chosen


def propose_evidence_regions(
    case: CaseSample,
    detector: FasterRCNNEvidenceProposer,
    output_dir: Path,
    top_k: int = 8,
    suspected_anatomical_tags: Optional[List[str]] = None,
    suspicious_strict: bool = False,
) -> List[EvidenceRegion]:
    return detector.propose(
        sample=case,
        output_dir=output_dir,
        top_k=top_k,
        suspected_anatomical_tags=suspected_anatomical_tags,
        suspicious_strict=suspicious_strict,
    )


