"""Pure-CPU unit tests for metadata-only candidate backend selection."""

from __future__ import annotations

from types import SimpleNamespace
import pytest

from ai_infra_moe.core.candidate import (
    CandidateInputSpec,
    candidate_backend,
    select_candidate_backend,
)
from ai_infra_moe.core.config import MoEConfig


@pytest.mark.parametrize(
    "n,e,k,dtype,device_type,expected",
    [
        (0, 1, 1, "float16", "cuda", "F"),
        (1, 1, 1, "bfloat16", "cuda", "F"),
        (4095, 128, 1, "float16", "cuda", "F"),
        (4096, 128, 1, "bfloat16", "cuda", "F"),
        (4097, 128, 1, "float16", "cuda", "D"),
        (4096, 129, 1, "bfloat16", "cuda", "D"),
        (1, 32, 1, "float32", "cuda", "D"),
        (2048, 32, 2, "torch.float16", "cuda", "F"),
        (2049, 32, 2, "torch.float16", "cuda", "D"),
        (16, 8, 2, "float16", "cpu", "D"),
    ],
)
def test_candidate_dispatch_boundaries(
    n: int,
    e: int,
    k: int,
    dtype: str,
    device_type: str,
    expected: str,
) -> None:
    cfg = MoEConfig(num_experts=e, hidden_size=8, intermediate_size=16, top_k=k)
    spec = CandidateInputSpec(shape=(n, 8), dtype=dtype, device_type=device_type)
    assert select_candidate_backend(spec, cfg) == expected


def test_non_2d_input_falls_back_to_d() -> None:
    cfg = MoEConfig(num_experts=8, hidden_size=8, intermediate_size=16, top_k=2)
    spec = CandidateInputSpec(shape=(1, 4, 8), dtype="bfloat16", device_type="cuda")
    assert select_candidate_backend(spec, cfg) == "D"


def test_candidate_backend_reads_tensor_metadata_without_torch() -> None:
    cfg = MoEConfig(num_experts=32, hidden_size=16, intermediate_size=32, top_k=2)
    fake_tensor = SimpleNamespace(
        shape=(128, 16),
        dtype="torch.bfloat16",
        device=SimpleNamespace(type="cuda"),
    )
    assert candidate_backend(fake_tensor, cfg) == "F"
