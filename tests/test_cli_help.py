from __future__ import annotations

import subprocess
import sys


CLI_MODULES = [
    "mace.cli.run_generator_only",
    "mace.cli.run_prompt_chain",
    "mace.cli.run_iteration",
    "mace.cli.run_rule_retrieval",
    "mace.cli.start_api_server",
]


def test_cli_help_commands() -> None:
    for module in CLI_MODULES:
        proc = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{module} --help failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower()
