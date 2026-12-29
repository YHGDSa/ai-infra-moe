"""Pure-CPU smoke tests for the unified ai-infra-moe CLI."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import pytest

from ai_infra_moe._compat import has_torch, has_transformers
from ai_infra_moe.cli.main import main
from ai_infra_moe.evidence.verify import sha256_file


def test_cli_doctor(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["doctor"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["package"] == "ai-infra-moe"
    assert payload["adapters"] == ["qwen15", "qwen3", "granite"]
    capabilities = {row["id"]: row for row in payload["capabilities"]}
    assert capabilities["cpu-core"]["implementation_status"] == "implemented"
    assert capabilities["bp1-fused-gemv"]["implementation_status"] == "granite_fp32_t1_decode_opt_in_implemented"
    assert "PASS" in capabilities["bp1-fused-gemv"]["historical_validation_status"]
    assert "FAIL" in capabilities["bp3-dual-track-bf16-v2"]["historical_validation_status"]
    assert payload["adapter_specs"]["granite"]["implementation_status"] == "fp32_triton_t1_gemv_static_graph"
    assert "historical_validation_status" in payload["adapter_specs"]["granite"]


def test_cli_trace_archives(capsys: pytest.CaptureFixture[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "github_upload").mkdir()
        sample = root / "github_upload/item.txt"
        sample.write_bytes(b"hello-moe")
        digest = sha256_file(sample)
        code = main(["trace-archives", "--root", str(root), "--sha256", digest])
        assert code == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["status"] == "bounded_scan_completed"
        assert len(summary["matches"]) == 1
        assert summary["unmatched_sha256"] == []


def test_cli_gpu_commands_fail_cleanly_without_optional_deps() -> None:
    if has_torch() and has_transformers():
        pytest.skip("Optional torch+transformers installed in environment")
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        code = main(["generate-optin", "--max-new-tokens", "16"])
    assert code == 2
    payload = json.loads(stderr.getvalue())
    assert payload["status"] == "missing_dependency"

    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        code = main(["verify-trajectory"])
    assert code == 4
    payload = json.loads(stderr.getvalue())
    assert payload["status"] == "not_migrated"


def test_cli_generate_optin_validates_bounds_before_torch(capsys) -> None:
    assert main(["generate-optin", "--max-new-tokens", "1"]) == 1
    assert "2..128" in capsys.readouterr().err


def test_bf16_runner_not_migrated(capsys):
    assert main(["verify-trajectory"]) == 4
    capture = capsys.readouterr()
    assert capture.out == ""
    error = json.loads(capture.err)
    assert error["status"] == "not_migrated" and "verify-trajectory" in error["error"]
    assert "Traceback" not in capture.err


def test_cli_forwards_explicit_decode_options(monkeypatch, capsys):
    from ai_infra_moe.cli import generate_optin

    monkeypatch.setattr(generate_optin, "run_generate_optin", lambda **opts: {
        **opts, "model_dir": str(opts["model_dir"])})
    assert main(["generate-optin", "--model-dir", "model", "--decode-kernel", "t1_gemv",
                 "--use-cuda-graph"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["model_dir"] == "model"
    assert (result["empty_fill"], result["decode_kernel"], result["use_cuda_graph"]) == ("on", "t1_gemv", True)


def test_trace_source_error_exit(tmp_path, capsys):
    assert main(["trace-archives", "--root", str(tmp_path / "missing")]) == 1
    assert json.loads(capsys.readouterr().out)["stop_reason"] == "source_error"


def test_trace_budget_exit_and_partial_receipt(tmp_path, capsys):
    source = tmp_path / "github_upload"
    source.mkdir()
    (source / "candidate").write_bytes(b"four")
    output = tmp_path / "receipt.json"
    args = ["trace-archives", "--root", str(tmp_path), "--max-bytes", "3", "--output", str(output)]
    assert main(args) == 3
    assert json.loads(capsys.readouterr().out)["stop_reason"] == "total_content_budget"
    receipt = output.read_bytes()
    assert json.loads(receipt)["status"] == "bounded_scan_incomplete"
    assert main(args) == 1
    assert output.read_bytes() == receipt


@pytest.mark.parametrize("module_target", ["ai_infra_moe", "ai_infra_moe.cli.main"])
def test_cli_module_invocation_has_no_runtime_warning(module_target: str) -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src_dir}
    run = subprocess.run(
        [sys.executable, "-B", "-m", module_target, "doctor"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0
    assert "RuntimeWarning" not in run.stderr
    assert json.loads(run.stdout)["package"] == "ai-infra-moe"
