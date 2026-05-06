#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

find . -type d -name "__pycache__" -prune -exec rm -rf {} +
find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete
rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info
rm -rf outputs logs tmp runs wandb checkpoints weights downloads artifacts cache

echo "[clean_release] cleaned cache and local experiment artifacts"
