$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

Get-ChildItem -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
Get-ChildItem -Recurse -File -Include *.pyc,*.pyo | Remove-Item -Force
Remove-Item -Recurse -Force .pytest_cache,.ruff_cache,.mypy_cache,build,dist -ErrorAction SilentlyContinue
Get-ChildItem -Directory -Filter *.egg-info | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force outputs,logs,tmp,runs,wandb,checkpoints,weights,downloads,artifacts,cache -ErrorAction SilentlyContinue

Write-Host "[clean_release] cleaned cache and local experiment artifacts"
