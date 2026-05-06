# Weights and External Assets

This repository does not include model weights, downloaded checkpoints, offline caches, or private dataset artifacts.

## Asset Categories

The code may need some or all of the following, depending on which workflow you run:

1. report-generation model weights or API-served model
2. detector checkpoint for region proposal workflows
3. optional scoring assets for CheXbert, RadGraph, GREEN, or RaTEScore
4. optional sentence-transformer weights for retrieval workflows

## Recommended Local Layout

Use a local structure like this:

```text
weights/
  detector/
  chexbert/
  ratescore/
models/
downloads/
outputs/
```

## Recommended Release Practice

For open-source publication, distribute assets by reference rather than committing them into git:

- put download links in the README or release notes
- provide manual download instructions
- optionally add a separate download script later for publicly accessible assets

## Current Code Behavior

Most MACE entrypoints already support explicit CLI paths for required assets. Prefer that over hard-coded local paths.

Examples:

- `--detector-checkpoint`
- `--detector-input`
- `--api-base`
- `--model-name`
- scoring-related CLI flags

## Important Note

Some metric code paths may still assume locally prepared resources. If you plan to publish this repository publicly, review those paths before the final release and convert any remaining hard-coded assumptions into CLI arguments or documented local conventions.
