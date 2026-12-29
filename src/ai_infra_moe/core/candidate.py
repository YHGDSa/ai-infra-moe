"""Metadata-only candidate dispatch contract and opt-in execution wrapper.

Migrated from ``moe_stage1/moe/candidate.py`` with a pure-CPU metadata spec
split out so dispatch boundaries can be unit-tested without PyTorch or CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ai_infra_moe._compat import UnimplementedFeatureError, require_torch
from ai_infra_moe.core.config import MoEConfig

BackendName = Literal["F", "D"]

MAX_F_ROUTED_SLOTS = 4096
MAX_F_EXPERTS = 128
SUPPORTED_F_DTYPES = frozenset({"float16", "bfloat16"})


@dataclass(frozen=True)
class CandidateInputSpec:
    """Tensor metadata used by ``select_candidate_backend`` without device reads."""

    shape: tuple[int, ...]
    dtype: str
    device_type: str

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def normalized_dtype(self) -> str:
        return self.dtype.removeprefix("torch.")

    @classmethod
    def from_tensor(cls, tensor: Any) -> CandidateInputSpec:
        """Extract metadata from a PyTorch tensor-like object."""
        device = getattr(tensor, "device", None)
        device_type = getattr(device, "type", str(device))
        return cls(
            shape=tuple(int(dim) for dim in tensor.shape),
            dtype=str(tensor.dtype),
            device_type=device_type,
        )


def select_candidate_backend(spec: CandidateInputSpec, config: MoEConfig) -> BackendName:
    """Pure metadata dispatch rule for opt-in candidate execution.

    ``F`` eligibility: CUDA FP16/BF16, 2D ``[T, H]``, ``T * K <= 4096``, and
    ``1 <= E <= 128``. All other inputs fall back to ``D`` (which preserves its
    own CUDA/dtype/inference checks at execution time).
    """
    if (
        spec.ndim == 2
        and spec.device_type == "cuda"
        and spec.normalized_dtype in SUPPORTED_F_DTYPES
        and spec.shape[0] * config.top_k <= MAX_F_ROUTED_SLOTS
        and 1 <= config.num_experts <= MAX_F_EXPERTS
    ):
        return "F"
    return "D"


def candidate_backend(hidden: Any, config: MoEConfig) -> BackendName:
    """Metadata-only dispatch for a tensor-like input and ``MoEConfig``."""
    return select_candidate_backend(CandidateInputSpec.from_tensor(hidden), config)


def moe_candidate(
    hidden: Any,
    router: Any,
    gate_proj: Any,
    up_proj: Any,
    down_proj: Any,
    config: MoEConfig,
    logits: Any = None,
) -> Any:
    """Execute opt-in MoE candidate (F when eligible, otherwise D).

    Tensor-level F/D implementations require ``torch`` and ``triton`` and will
    be connected in Round 2 migration; this guard enforces explicit boundary
    errors when optional dependencies are absent.
    """
    require_torch("moe_candidate")
    selected = candidate_backend(hidden, config)
    raise UnimplementedFeatureError("core.candidate.moe_candidate")
