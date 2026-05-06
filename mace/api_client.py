from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import urlparse

import requests


def resolve_api_key(explicit_api_key: str = "") -> str:
    key = str(explicit_api_key or "").strip()
    if key:
        return key
    for env_name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "API_KEY"):
        env_val = str(os.getenv(env_name, "")).strip()
        if env_val:
            return env_val
    return ""


def extract_message_text(data: Dict[str, Any]) -> str:
    message = data["choices"][0]["message"]
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(str(part.get("text", "")))
        if text_parts:
            return "\n".join(text_parts).strip()
        return json.dumps(content, ensure_ascii=False)
    if content is None:
        return ""
    return str(content)


def _local_image_to_data_url(path: str) -> str:
    p = Path((path or "").strip())
    if not p.exists() or not p.is_file():
        return path
    mime, _ = mimetypes.guess_type(p.name)
    if not mime:
        mime = "image/jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _should_inline_local_images(api_base: str) -> bool:
    force_inline = str(os.getenv("MACE_INLINE_LOCAL_IMAGES", os.getenv("ACE_INLINE_LOCAL_IMAGES", ""))).strip().lower()
    if force_inline in {"1", "true", "yes", "on"}:
        return True
    base = str(api_base or "").strip()
    if not base:
        return False
    try:
        parsed = urlparse(base)
    except Exception:
        return False
    host = (parsed.hostname or "").strip().lower()
    # Many local OpenAI-compatible VLM servers still expect HTTP/data/file URLs.
    # Inline local images by default to keep multimodal requests portable.
    if host in {"localhost", "127.0.0.1", "::1"}:
        return True
    return bool(host)


def _prepare_payload_for_provider(api_base: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    # Remote providers generally cannot read local filesystem paths in image_url.
    if not _should_inline_local_images(api_base):
        return payload
    if not isinstance(payload, dict):
        return payload
    messages = payload.get("messages", [])
    if not isinstance(messages, list):
        return payload

    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") != "image_url":
                continue
            image_url = part.get("image_url")
            if not isinstance(image_url, dict):
                continue
            url = str(image_url.get("url", "")).strip()
            if not url:
                continue
            if url.startswith(("http://", "https://", "data:")):
                continue
            image_url["url"] = _local_image_to_data_url(url)
    return payload


def _build_chat_completions_url(api_base: str) -> str:
    base = str(api_base or "").strip().rstrip("/")
    if not base:
        raise ValueError("--mode api requires --api-base <API_BASE_URL>")

    low = base.lower()
    if low.endswith("/v1/chat/completions") or low.endswith("/chat/completions"):
        return base
    if low.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def call_chat_completions(
    *,
    api_base: str,
    api_key: str,
    payload: Dict[str, Any],
    timeout: int,
    retries: int,
    backoff_seconds: float = 1.2,
    caller: str = "API",
) -> Tuple[str, Dict[str, Any]]:
    if not str(api_base or "").strip():
        raise ValueError("--mode api requires --api-base <API_BASE_URL>")
    url = _build_chat_completions_url(api_base)
    headers = {"Content-Type": "application/json"}
    resolved_key = resolve_api_key(api_key)
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"
    payload = _prepare_payload_for_provider(api_base, payload)

    last_err: Exception | None = None
    debug_api = str(os.getenv("MACE_DEBUG_API", "")).strip().lower() in {"1", "true", "yes", "on"}
    max_tries = max(0, int(retries)) + 1
    for i in range(max_tries):
        try:
            print(f"[MACE-API][{caller}] request {i + 1}/{max_tries} -> {url}")
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code >= 400:
                body = (resp.text or "").strip()
                body_preview = body[:300] if debug_api else ""
                msg = f"HTTP {resp.status_code} from {url}."
                if body_preview:
                    msg += f" Response preview: {body_preview}"
                raise RuntimeError(msg)
            try:
                data = resp.json()
            except Exception as exc:
                body = (resp.text or "").strip()
                body_preview = body[:300] if debug_api else ""
                msg = f"{caller} returned non-JSON response from {url}."
                if body_preview:
                    msg += f" Response preview: {body_preview}"
                raise RuntimeError(msg) from exc
            raw_text = extract_message_text(data if isinstance(data, dict) else {})
            return raw_text, data if isinstance(data, dict) else {}
        except Exception as exc:
            last_err = exc
            print(f"[MACE-API][{caller}] request {i + 1}/{max_tries} failed: {type(exc).__name__}: {exc}")
            if i < max(0, int(retries)):
                time.sleep(backoff_seconds * (i + 1))

    raise RuntimeError(f"{caller} failed: {last_err}")


