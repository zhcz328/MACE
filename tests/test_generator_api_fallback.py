from __future__ import annotations

import json
from pathlib import Path

import pytest

from mace.generator import APIGeneratorConfig, ReportGenerator
from mace.schema import CaseSample


def _load_demo_sample() -> CaseSample:
    first_line = Path("mace/data/cases_demo.jsonl").read_text(encoding="utf-8").splitlines()[0]
    return CaseSample.from_dict(json.loads(first_line))


def test_api_failure_falls_back_with_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = _load_demo_sample()
    gen = ReportGenerator(
        APIGeneratorConfig(
            mode="api",
            api_base="http://127.0.0.1:9/v1",
            model_name="dummy-model",
            fail_on_api_error=False,
        )
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("synthetic api failure")

    monkeypatch.setattr(gen, "_call_api", _boom)
    result = gen.generate_from_evidence(
        sample=sample,
        selected_rules=[],
        evidence_regions=[],
        region_observations=[],
    )
    assert result["fallback_used"] is True
    assert result["generation_backend"] == "heuristic_fallback"
    assert "synthetic api failure" in result["api_error"]
    assert result["pred_report"].strip()


def test_api_failure_raises_when_fail_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = _load_demo_sample()
    gen = ReportGenerator(
        APIGeneratorConfig(
            mode="api",
            api_base="http://127.0.0.1:9/v1",
            model_name="dummy-model",
            fail_on_api_error=True,
        )
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("synthetic api failure")

    monkeypatch.setattr(gen, "_call_api", _boom)
    with pytest.raises(RuntimeError, match="synthetic api failure"):
        gen.generate_from_evidence(
            sample=sample,
            selected_rules=[],
            evidence_regions=[],
            region_observations=[],
        )
