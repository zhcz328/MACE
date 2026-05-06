from __future__ import annotations

from pathlib import Path


def test_release_cleanup_scripts_exist() -> None:
    assert Path("scripts/clean_release.sh").exists()
    assert Path("scripts/clean_release.ps1").exists()


def test_gitignore_covers_release_artifacts() -> None:
    text = Path(".gitignore").read_text(encoding="utf-8")
    required_entries = [
        "__pycache__/",
        "*.py[cod]",
        "outputs/",
        "logs/",
        "tmp/",
        "runs/",
        "wandb/",
        "checkpoints/",
        "weights/",
        "downloads/",
        "*.zip",
    ]
    for entry in required_entries:
        assert entry in text, f"missing .gitignore entry: {entry}"
