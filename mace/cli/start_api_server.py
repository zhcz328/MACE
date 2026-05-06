from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _infer_backend(backend: str) -> str:
    if backend != "auto":
        return backend
    return "vllm"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(allow_abbrev=False, description="Start an OpenAI-compatible API server for MACE.")
    p.add_argument("--backend", choices=["auto", "vllm", "custom-script"], default="auto")
    p.add_argument("--model", required=True, help="Model name/path.")
    p.add_argument("--served-model-name", default="", help="OpenAI served model name.")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--dtype", default="auto", help="Only used by custom-script backend when supported by that script.")
    p.add_argument("--omp-num-threads", default="1")
    p.add_argument("--custom-server-script", default="", help="Path to a local Python server script for --backend custom-script.")
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Only used by vLLM backend.",
    )
    p.add_argument(
        "--vllm-extra-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra args appended to vLLM command. Put it at the end.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    backend = _infer_backend(args.backend)
    served = str(args.served_model_name or "").strip() or args.model

    env = dict(os.environ)
    if str(args.omp_num_threads or "").strip():
        env["OMP_NUM_THREADS"] = str(args.omp_num_threads)

    if backend == "vllm":
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            args.model,
            "--served-model-name",
            served,
            "--host",
            args.host,
            "--port",
            str(args.port),
        ]
        if args.trust_remote_code:
            cmd.append("--trust-remote-code")
        if args.vllm_extra_args:
            cmd.extend(args.vllm_extra_args)
    else:
        custom_server = Path(str(args.custom_server_script or "").strip())
        if not str(custom_server).strip():
            raise ValueError("--custom-server-script is required when --backend custom-script is selected.")
        if not custom_server.exists():
            raise FileNotFoundError(f"Custom server script not found: {custom_server}")
        cmd = [
            sys.executable,
            str(custom_server),
            "--model",
            args.model,
            "--served-model-name",
            served,
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--dtype",
            args.dtype,
        ]

    print(f"[mace-start-api] backend={backend} model={args.model} served={served} host={args.host} port={args.port}")
    print(f"[mace-start-api] cmd={' '.join(cmd)}")
    raise SystemExit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()

