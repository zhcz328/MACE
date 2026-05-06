from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from mace.generator import APIGeneratorConfig


@dataclass
class ReflectorConfig:
    mode: str = "rule"  # rule | api
    api_base: str = ""
    api_key: str = ""
    model_name: str = ""
    timeout: int = 300
    retries: int = 2
    temperature: float = 0.0
    max_tokens: int = 1200


@dataclass
class CuratorConfig:
    mode: str = "rule"  # rule | api
    api_base: str = ""
    api_key: str = ""
    model_name: str = ""
    timeout: int = 300
    retries: int = 2
    temperature: float = 0.0
    max_tokens: int = 1800


@dataclass
class IterationConfig:
    codex_path: Path
    cases_jsonl: Path
    output_dir: Path
    retriever_top_k: int = 12
    update_codex: bool = True
    generator: APIGeneratorConfig = field(default_factory=APIGeneratorConfig)
    reflector: ReflectorConfig = field(default_factory=ReflectorConfig)
    curator: CuratorConfig = field(default_factory=CuratorConfig)


