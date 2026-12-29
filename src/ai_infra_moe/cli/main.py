"""Unified CLI entrypoint (``ai-infra-moe`` / ``python -m ai_infra_moe.cli.main``)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Sequence

from ai_infra_moe._compat import MissingOptionalDependencyError, UnimplementedFeatureError, dependency_status
from ai_infra_moe.adapters.base import ADAPTER_REGISTRY, list_adapters
from ai_infra_moe.core.contracts import CAPABILITY_MATRIX
from ai_infra_moe.evidence.archive_trace import DEFAULT_BUDGET, scan_archives
from ai_infra_moe.evidence.verify import InvalidEvidence, verify_evidence


def _cmd_doctor(_args: argparse.Namespace) -> int:
    payload = {
        "package": "ai-infra-moe",
        "optional_dependencies": dependency_status(),
        "adapters": list(list_adapters()),
        "adapter_specs": {k: asdict(v) for k, v in ADAPTER_REGISTRY.items()},
        "capabilities": [asdict(item) for item in CAPABILITY_MATRIX],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_verify_evidence(args: argparse.Namespace) -> int:
    try:
        spec_path = args.root / args.spec
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        result, code = verify_evidence(args.root, spec)
    except (InvalidEvidence, OSError, ValueError, KeyError, TypeError) as exc:
        result, code = {"status": "invalid_evidence", "error": str(exc), "gpu_executed": False}, 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return code


def _cmd_trace_archives(args: argparse.Namespace) -> int:
    try:
        targets = set(args.sha256 or [])
        if args.verification_json is not None:
            verification = json.loads(args.verification_json.read_text(encoding="utf-8"))
            targets.update(entry["expected"] for entry in verification.get("archive_conflicts", []))
        budget = None if args.max_bytes is None else {**DEFAULT_BUDGET, "total_bytes": args.max_bytes}
        result = scan_archives(args.root, targets, budget)
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as exc:
        print(json.dumps({"status": "source_error", "error": str(exc)}), file=sys.stderr)
        return 1
    summary = {
        key: result[key]
        for key in ("status", "counts", "archives", "git_sources", "matches", "stop_reason", "unmatched_sha256")
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if result["stop_reason"] == "source_error":
        return 1
    return 0 if result["status"] == "bounded_scan_completed" else 3


def _trace_byte_limit(value: str) -> int:
    limit = int(value)
    if not 0 <= limit <= DEFAULT_BUDGET["total_bytes"]:
        raise argparse.ArgumentTypeError(f"expected a byte limit from 0 to {DEFAULT_BUDGET['total_bytes']}")
    return limit


def _cmd_generate_optin(args: argparse.Namespace) -> int:
    from ai_infra_moe.cli.generate_optin import run_generate_optin

    result = run_generate_optin(
        model_dir=args.model_dir,
        empty_fill=args.empty_fill,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        output_dir=args.output_dir,
        decode_kernel=args.decode_kernel,
        expert_weight_dtype=args.expert_weight_dtype,
        use_cuda_graph=args.use_cuda_graph,
        cache_dir=args.triton_cache_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_verify_trajectory(_args: argparse.Namespace) -> int:
    from ai_infra_moe.cli.verify_trajectory import run_verify_trajectory

    run_verify_trajectory()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-infra-moe",
        description="Modular MoE operators, adapters, evidence verification, and opt-in CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doctor = sub.add_parser("doctor", help="Inspect optional deps, adapters, and capability matrix.")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_verify = sub.add_parser("verify-evidence", help="Run read-only SHA-256 evidence verification.")
    p_verify.add_argument("--root", type=Path, default=Path.cwd())
    p_verify.add_argument("--spec", required=True, help="Path to the evidence specification.")
    p_verify.set_defaults(func=_cmd_verify_evidence)

    p_trace = sub.add_parser("trace-archives", help="Run bounded read-only SHA-256 scan over archives.")
    p_trace.add_argument("--root", type=Path, default=Path.cwd())
    p_trace.add_argument("--sha256", action="append", help="Target SHA-256 digest (repeatable).")
    p_trace.add_argument("--verification-json", type=Path, help="Load expected SHAs from archive_conflicts.")
    p_trace.add_argument("--output", type=Path, help="Write full trace JSON (refuses overwrite).")
    p_trace.add_argument("--max-bytes", type=_trace_byte_limit, help="Lower the default content byte budget.")
    p_trace.set_defaults(func=_cmd_trace_archives)

    p_gen = sub.add_parser("generate-optin", help="Scoped FP32 Granite opt-in generation (requires [hf]+[cuda]).")
    p_gen.add_argument("--empty-fill", choices=["on", "off"], default="on")
    p_gen.add_argument("--model-dir", type=Path, help="Local verified Granite model directory.")
    p_gen.add_argument("--decode-kernel", choices=["triton", "t1_gemv"], default="triton")
    p_gen.add_argument("--expert-weight-dtype", choices=["fp32", "bf16"], default="fp32")
    p_gen.add_argument("--use-cuda-graph", action="store_true")
    p_gen.add_argument("--triton-cache-dir", type=Path)
    p_gen.add_argument("--prompt", default="Hello, please introduce yourself.")
    p_gen.add_argument("--max-new-tokens", type=int, default=64)
    p_gen.add_argument("--output-dir", type=Path)
    p_gen.set_defaults(func=_cmd_generate_optin)

    p_traj = sub.add_parser("verify-trajectory", help="Fixed-prompt BF16 mixed trajectory check (requires [hf]+[cuda]).")
    p_traj.set_defaults(func=_cmd_verify_trajectory)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except MissingOptionalDependencyError as exc:
        print(json.dumps({"status": "missing_dependency", "error": str(exc)}), file=sys.stderr)
        return 2
    except UnimplementedFeatureError as exc:
        print(json.dumps({"status": "not_migrated", "error": str(exc)}), file=sys.stderr)
        return 4
    except (OSError, RuntimeError, ValueError) as exc:
        if args.command != "generate-optin":
            raise
        payload = {"status": "execution_error", "error": str(exc)}
        if hasattr(exc, "snapshot"):
            payload.update(memory=exc.snapshot, required_bytes=exc.required_bytes)
        print(json.dumps(payload), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
