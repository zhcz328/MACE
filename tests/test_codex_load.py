from __future__ import annotations

import json
from pathlib import Path

from mace.codex_store import ClinicalCodexStore


def test_codex_seed_loads() -> None:
    codex = ClinicalCodexStore(Path("mace/data/codex_seed.json")).load()
    assert codex.version
    assert isinstance(codex.rules, list)


def test_rulebank_loads_as_codex_shape() -> None:
    codex = ClinicalCodexStore(Path("mace/data/rulebank_v4.json")).load()
    assert codex.version
    assert len(codex.rules) > 0
    assert all(rule.rule_id for rule in codex.rules)


def test_all_data_json_assets_parse() -> None:
    for path in Path("mace/data").glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(payload, dict), f"{path} must contain a top-level JSON object"
