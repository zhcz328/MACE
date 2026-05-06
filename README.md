# MACE: Validation-Gated Clinical Codex Evolution for Radiology Report Generation

## 🧭 Overview

This repository contains a compact Python implementation of the MACE workflow, including command-line entrypoints, small demo inputs, seed codex assets, rule-bank assets, and optional hooks for API-backed generation, detector outputs, retrieval, and scoring.

## 📦 Release Scope

This repository is intended as a **lightweight anonymous research artifact** for code inspection, method development, and smoke-test demonstration.

Included:

* core MACE Python modules;
* CLI entrypoints under `mace/cli/`;
* small demo cases under `mace/data/`;
* seed Clinical Codex and rule-bank JSON assets;
* optional hooks for report-generation APIs, detector outputs, retrieval, and scoring;
* minimal tests and release-hygiene utilities.

Full experimental reproduction requires external datasets, checkpoints, scoring assets, model-serving infrastructure, and experiment-specific configurations that are not bundled with this artifact.

## 🗂️ Repository Layout

```text
mace_open_source_release/
├── mace/
│   ├── cli/                  # Command-line workflows
│   ├── data/                 # Demo cases, seed codex, and rule-bank assets
│   ├── scripts/              # Verification and utility scripts
│   ├── api_client.py         # OpenAI-compatible chat-completions client helper
│   ├── generator.py          # Clinical Narrative Synthesizer components
│   ├── reflector.py          # Discrepancy distillation components
│   ├── curator.py            # Codex/rule aggregation components
│   ├── validator.py          # Metric-gated validation utilities
│   └── *.py                  # Supporting modules
├── LICENSE
├── NOTICE
├── README.md
├── WEIGHTS.md
├── pyproject.toml
└── requirements.txt
```

## 🛠️ Installation

1. Clone, download, or unpack this repository.

   ```bash
   cd <MACE_PROJECT_DIR>
   ```

2. Create a Python environment.

   ```bash
   python -m venv .venv
   ```

   Linux/macOS:

   ```bash
   source .venv/bin/activate
   ```

   Windows PowerShell:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

3. Install dependencies.

   ```bash
   pip install -r requirements.txt
   ```

Some optional evaluation paths require additional local packages, checkpoints, or metric assets beyond `requirements.txt`. See [Weights and External Assets](#-weights-and-external-assets).

## 🚀 Quick Start: No-Weight Smoke Test

Run the generator in heuristic mode on one demo case:

```bash
python -m mace.cli.run_generator_only \
  --cases mace/data/cases_demo.jsonl \
  --output outputs/demo_generator/generation_outputs.jsonl \
  --run-all \
  --mode heuristic \
  --max-cases 1
```

This command does **not** require model weights, GPU access, external datasets, detector checkpoints, metric assets, or a running API server. It only verifies that the package imports correctly and that the generator pipeline can write a valid JSONL output file.

A compact heuristic MACE iteration can also be run with:

```bash
python -m mace.cli.run_iteration \
  --codex mace/data/codex_seed.json \
  --cases mace/data/cases_demo.jsonl \
  --output-dir outputs/demo_iteration \
  --mode heuristic \
  --no-update-codex
```

This uses bundled demo cases and seed codex assets. It is intended for smoke testing and code inspection, not benchmark reproduction.

## 🔌 API-Backed Generation

For model-backed generation, provide your own inference service endpoint and model name:

```bash
python -m mace.cli.run_generator_only \
  --cases mace/data/cases_demo.jsonl \
  --output outputs/api_generator/generation_outputs.jsonl \
  --run-all \
  --mode api \
  --api-base <API_BASE_URL> \
  --model-name <MODEL_NAME>
```

Where:

| Argument       | Meaning                                                                                                                                                                    |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--api-base`   | Base URL for the model inference service. This may point to a local server, a remote self-hosted server, an institutional endpoint, or another OpenAI-compatible endpoint. |
| `--model-name` | Model identifier exposed by the inference service.                                                                                                                         |
| `--api-key`    | Optional explicit API key. If omitted, the code may check environment variables such as `OPENAI_API_KEY`, `GEMINI_API_KEY`, and `API_KEY`.                                 |

The API client builds an OpenAI-compatible chat-completions request. If `--api-base` ends with `/v1`, the client appends `/chat/completions`; otherwise it appends `/v1/chat/completions` unless the full chat-completions path is already provided.

The repository does not bundle a default model endpoint, model weights, or model-serving stack. API-backed modes require the user to provide a valid endpoint.

Examples:

```bash
# Example: local OpenAI-compatible server
python -m mace.cli.run_generator_only \
  --cases mace/data/cases_demo.jsonl \
  --output outputs/api_generator/generation_outputs.jsonl \
  --run-all \
  --mode api \
  --api-base http://127.0.0.1:8000/v1 \
  --model-name <LOCAL_MODEL_NAME>
```

```bash
# Example: remote OpenAI-compatible endpoint
python -m mace.cli.run_generator_only \
  --cases mace/data/cases_demo.jsonl \
  --output outputs/api_generator/generation_outputs.jsonl \
  --run-all \
  --mode api \
  --api-base https://<your-api-host>/v1 \
  --model-name <MODEL_NAME>
```

## 🔁 Single-Round Codex Evolution Workflow

Run one offline MACE evolution round:

```bash
python -m mace.cli.run_prompt_chain \
  --codex mace/data/codex_seed.json \
  --rule-bank mace/data/rulebank_v4.json \
  --cases mace/data/cases_demo.jsonl \
  --output-dir outputs/demo_round \
  --generator-mode heuristic \
  --reflector-mode rule \
  --curator-mode rule \
  --max-cases 2
```

This workflow runs:

1. **CNS** — Clinical Narrative Synthesizer report generation;
2. **EDA** — discrepancy distillation and aggregation;
3. **MVG** — metric-validated candidate update admission.

`run_prompt_chain` supports both heuristic and API-backed generator modes:

* use `--generator-mode heuristic` for zero-endpoint smoke tests;
* use `--generator-mode api` with `--api-base <API_BASE_URL>` for model-backed generation.

For an API-backed single-round run:

```bash
python -m mace.cli.run_prompt_chain \
  --codex mace/data/codex_seed.json \
  --rule-bank mace/data/rulebank_v4.json \
  --cases mace/data/cases_demo.jsonl \
  --output-dir outputs/demo_round_api \
  --generator-mode api \
  --api-base <API_BASE_URL> \
  --generator-model <GENERATOR_MODEL_NAME> \
  --reflector-mode rule \
  --curator-mode rule \
  --max-cases 2
```

To write an updated codex draft:

```bash
python -m mace.cli.run_prompt_chain \
  --codex mace/data/codex_seed.json \
  --rule-bank mace/data/rulebank_v4.json \
  --cases mace/data/cases_demo.jsonl \
  --output-dir outputs/demo_round \
  --generator-mode heuristic \
  --reflector-mode rule \
  --curator-mode rule \
  --write-updated-codex outputs/demo_round/codex_updated.json \
  --max-cases 2
```

For benchmark or evaluation runs, use `--fail-on-generator-error` to avoid mixing API outputs with heuristic fallback outputs. If fallback is allowed, output records include structured metadata such as `fallback_used`, `generation_backend`, and `api_error`.

## 🔄 Multi-Round Codex Evolution

The multi-round runner chains updated codex snapshots across rounds:

```bash
python -m mace.cli.run_multiround_chain \
  --seed-codex mace/data/codex_seed.json \
  --rounds 3 \
  --output-dir outputs/multiround \
  --cases-per-round 20 \
  --python-exe python
```

The multi-round wrapper forwards a subset of options to `run_prompt_chain`. Confirm required API, scoring, and asset configuration before using it for non-demo experiments.

## 🧬 Clinical Codex Assets

The release includes a minimal public asset set under `mace/data/`:

| File                                    | Purpose                                              |
| --------------------------------------- | ---------------------------------------------------- |
| `cases_demo.jsonl`                      | Small demo input file for smoke tests.               |
| `codex_seed.json`                       | Initial Clinical Codex seed.                         |
| `codex_ab_minimal_v1.json`              | Minimal ablation-style codex asset.                  |
| `codex_curated_region_observation.json` | Curated region/observation codex variant.            |
| `rulebank_v4.json`                      | Main rule bank used for rule matching and promotion. |
| `rulebank_light_observation.json`       | Lighter observation-oriented rule-bank variant.      |

These files are intended for code inspection and smoke testing. They are not sufficient for full experimental reproduction.

## 📁 Weights and External Assets

Model weights and downloaded checkpoints are intentionally excluded.

Depending on the workflow, users may need to provide:

* a report-generation model served through an API endpoint;
* detector checkpoints or precomputed detector outputs for region-aware workflows;
* CheXbert, RadGraph, GREEN, RaTEScore, or other metric assets;
* optional sentence-transformer weights for retrieval workflows;
* public or private radiology datasets prepared in the expected JSONL format.

See [WEIGHTS.md](WEIGHTS.md) for recommended local asset categories and path conventions.

## ⚖️ Optional Scoring and Evaluation

Some entrypoints support optional scoring flags, including:

* text metrics such as BLEU, ROUGE, METEOR, BERTScore, and SacreBLEU where available;
* CheXbert-related scoring hooks;
* RadGraph / GREEN integration hooks;
* RaTEScore support.

These paths may require external checkpoints, local metric repositories, model weights, or additional packages. Treat them as optional research utilities, not zero-config evaluation scripts.

Example generator call with scoring flags should only be used after the required local metric assets are configured:

```bash
python -m mace.cli.run_generator_only \
  --cases <CASES_JSONL> \
  --output outputs/scored_generation/generation_outputs.jsonl \
  --run-all \
  --mode api \
  --api-base <API_BASE_URL> \
  --model-name <MODEL_NAME> \
  --score \
  --score-output outputs/scored_generation/score.json
```

Warnings about missing optional scoring packages or assets are expected in no-weight smoke tests. They should not be interpreted as benchmark results.

## 🧾 Data Format

Demo cases are stored as JSONL rows. A minimal row contains fields such as:

```json
{
  "case_id": "demo_0001",
  "context": {
    "visible_regions": ["left_lung", "right_lung"],
    "finding_candidates": ["pleural_effusion_left"],
    "view_position": "PA"
  },
  "ref_report": "Findings: ... Impression: ...",
  "image_path": "",
  "structured_input": {}
}
```

For image-backed or region-aware workflows, users must provide valid local or accessible image paths and any required detector outputs or checkpoints.

## 🧪 Development Checks

Useful local checks before modifying or packaging the repository:

```bash
python -m compileall -q mace

python -m mace.cli.run_generator_only --help
python -m mace.cli.run_prompt_chain --help
python -m mace.cli.run_iteration --help
python -m mace.cli.run_rule_retrieval --help
python -m mace.cli.start_api_server --help
```

Recommended smoke test:

```bash
python -m mace.cli.run_generator_only \
  --cases mace/data/cases_demo.jsonl \
  --output outputs/demo_generator/generation_outputs.jsonl \
  --run-all \
  --mode heuristic \
  --max-cases 1
```

Recommended codex write-path smoke test:

```bash
python -m mace.cli.run_prompt_chain \
  --codex mace/data/codex_seed.json \
  --rule-bank mace/data/rulebank_v4.json \
  --cases mace/data/cases_demo.jsonl \
  --output-dir outputs/test_chain_write \
  --generator-mode heuristic \
  --max-cases 1 \
  --write-updated-codex outputs/test_chain_write/codex_updated.json
```

## ⚠️ Known Limitations

* This repository is a lightweight research artifact, not a polished production framework.
* Full paper reproduction assets are not included.
* Some advanced workflows require user-provided APIs, checkpoints, detector outputs, metric assets, or prepared datasets.
* The bundled demo cases are for code inspection and smoke testing only.
* Optional metric hooks may warn or skip metrics when external assets are unavailable.
* Benchmark or evaluation runs should use fail-fast behavior for generator errors and should not report results from runs that silently fall back to heuristic generation.
* Clinical claims should not be made from the bundled demo cases.

## ✅ Open-Source and Artifact Release Checklist

Before sharing or packaging this artifact, confirm:

* all `__pycache__/` directories and `*.pyc` files have been removed;
* no private paths, credentials, checkpoints, datasets, logs, or temporary experiment outputs are committed;
* no external model weights or downloaded metric assets are bundled accidentally;
* `LICENSE` and `pyproject.toml` use anonymous metadata during double-blind review;
* third-party code and optional integrations are accurately documented in `NOTICE`;
* README commands are tested from a clean checkout;
* any full reproduction claims are backed by actual scripts, configs, assets, and instructions.

For a final identified public release after the review period, replace anonymous metadata with the appropriate author, organization, license, and citation information.

## 🏥 Clinical and Research-Use Disclaimer

This software is for research use only. It is not intended for clinical diagnosis, treatment, triage, or deployment in patient care. Users are responsible for validating any system built from this code under applicable clinical, regulatory, privacy, and institutional requirements before any real-world use.

## 📚 Citation

Citation information will be added after the review period.

## 📄 License

See [LICENSE](LICENSE) and [NOTICE](NOTICE).
