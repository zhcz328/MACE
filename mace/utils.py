from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    if payload:
        payload += "\n"
    path.write_text(payload, encoding="utf-8")


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def stable_signature(obj: Dict[str, Any], fields: List[str]) -> str:
    key = {f: obj.get(f) for f in fields}
    return sha1_text(json.dumps(key, sort_keys=True, ensure_ascii=False))


def _strip_json_fence(text: str) -> str:
    s = str(text or "").strip()
    if not s.startswith("```"):
        return s
    lines = s.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _extract_fenced_blocks(text: str) -> List[str]:
    blocks: List[str] = []
    for match in re.finditer(r"```(?:json|JSON)?\s*(.*?)```", str(text or ""), flags=re.DOTALL):
        body = str(match.group(1) or "").strip()
        if body:
            blocks.append(body)
    return blocks


def _extract_balanced_json_object(text: str) -> str:
    s = str(text or "")
    starts = [idx for idx, ch in enumerate(s) if ch == "{"]
    for start in starts:
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(s)):
            ch = s[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return s[start : idx + 1]
    raise ValueError("No JSON object found in response")


def parse_json_object(text: str) -> Dict[str, Any]:
    """Parse JSON object from raw LLM output with tolerant extraction."""
    s = str(text or "").strip().lstrip("\ufeff")
    if not s:
        raise ValueError("Empty response")
    candidates: List[str] = []
    seen: set[str] = set()

    def add_candidate(candidate: str) -> None:
        cand = str(candidate or "").strip()
        if cand and cand not in seen:
            seen.add(cand)
            candidates.append(cand)

    add_candidate(s)
    add_candidate(_strip_json_fence(s))
    for block in _extract_fenced_blocks(s):
        add_candidate(block)
    try:
        add_candidate(_extract_balanced_json_object(s))
    except ValueError:
        pass

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if isinstance(obj, dict):
            return obj
        last_error = ValueError("Top-level JSON must be an object")

    if last_error is not None:
        raise last_error
    raise ValueError("No JSON object found in response")


def image_path_to_data_url(path: str) -> str:
    """Return path/URL for image_url payload, preferring local path passthrough."""
    p = (path or "").strip()
    if not p:
        return ""
    if p.startswith(("http://", "https://", "data:", "file://")):
        return p
    fp = Path(p)
    if fp.exists() and fp.is_file():
        return fp.as_posix()
    return path


def expand_cli_path(path: str) -> str:
    """Expand shell-like env vars/home in CLI path strings."""
    raw = str(path or "").strip()
    if not raw:
        return raw
    return os.path.expandvars(os.path.expanduser(raw))


def parse_path_mappings(rows: List[str]) -> List[tuple[str, str]]:
    """
    Parse CLI path mappings like:
      --path-map /data/project=/workspace/project
    """
    out: List[tuple[str, str]] = []
    for raw in rows or []:
        s = str(raw or "").strip()
        if not s or "=" not in s:
            continue
        src, dst = s.split("=", 1)
        src = str(src).strip()
        dst = str(dst).strip()
        if not src or not dst:
            continue
        out.append((src.rstrip("/\\"), dst.rstrip("/\\")))
    return out


def remap_path_prefix(path: str, mappings: List[tuple[str, str]]) -> str:
    p = str(path or "").strip()
    if not p:
        return p
    normalized = p.replace("\\", "/")
    for src, dst in mappings or []:
        src_n = str(src).replace("\\", "/").rstrip("/")
        dst_n = str(dst).replace("\\", "/").rstrip("/")
        if not src_n:
            continue
        if normalized == src_n:
            return dst_n
        if normalized.startswith(src_n + "/"):
            return dst_n + normalized[len(src_n) :]
    return p


def remap_case_row_paths(row: Dict[str, Any], mappings: List[tuple[str, str]]) -> Dict[str, Any]:
    """
    Remap absolute path prefixes inside a case JSON row.
    Only touches image/segmentation paths and keeps other fields unchanged.
    """
    if not mappings:
        return row
    out = dict(row or {})
    out["image_path"] = remap_path_prefix(str(out.get("image_path", "")), mappings)
    ctx = out.get("context", {})
    if isinstance(ctx, dict):
        ctx2 = dict(ctx)
        ctx2["image_path"] = remap_path_prefix(str(ctx2.get("image_path", "")), mappings)
        segs = ctx2.get("segmentation_paths", [])
        if isinstance(segs, list):
            ctx2["segmentation_paths"] = [remap_path_prefix(str(x), mappings) for x in segs]
        out["context"] = ctx2
    return out
