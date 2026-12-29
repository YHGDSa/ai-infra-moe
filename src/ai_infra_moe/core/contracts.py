"""Shared numeric contracts, logit tolerances, and capability matrix records.

Consolidates constants previously duplicated across ``stage4/model_utils.py``,
``stage4/run.py``, ``stage13/verify_trajectory.py``, and ``stage14/capability_matrix.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class LogitTolerance:
    """Frozen Stage 4 full-model logits thresholds. KV tensors have separate criteria."""

    atol: float = 0.1
    rtol: float = 0.03
    relative_l2_limit: float = 0.02

    def __post_init__(self) -> None:
        if self.atol < 0 or self.rtol < 0 or self.relative_l2_limit < 0:
            raise ValueError("Tolerance bounds must be non-negative")


DEFAULT_LOGIT_TOLERANCE = LogitTolerance()


@dataclass(frozen=True)
class RuntimeNumericContract:
    """Process-local deterministic and reduced-precision settings from stage4/model_utils.py."""

    cublas_workspace_config: str = ":4096:8"
    deterministic_algorithms: bool = True
    allow_bf16_reduced_precision_reduction: bool = False
    allow_fp16_reduced_precision_reduction: bool = False
    allow_tf32: bool = False


@dataclass(frozen=True)
class CapabilityRecord:
    """Package implementation and scoped historical validation are separate fields."""

    id: str
    implementation_status: str
    historical_validation_status: str
    evidence: str


CAPABILITY_MATRIX: tuple[CapabilityRecord, ...] = (
    CapabilityRecord("granite-bf16-expert-storage", "fp32_activation_opt_in_implemented",
                     "Round 4-A compares native BF16 expert storage against FP32 storage", "archived project validation"),
    CapabilityRecord("cpu-core", "implemented", "Stage 2 reference core delivery", "archived project validation"),
    CapabilityRecord("qwen3-layer", "contract_only", "Stage 3 single-layer BF16/FP16", "archived project validation"),
    CapabilityRecord("fp32", "granite_fp32_runner_implemented", "Stage 4 FP32 scoped validation", "archived project validation"),
    CapabilityRecord("bf16-triton", "runner_pending", "Stage 4/5 cached decode failure and localization", "archived project validation"),
    CapabilityRecord("lookup-scheduling", "pending", "Stage 6 NO_PROMOTION", "archived project validation"),
    CapabilityRecord("fill-experiment", "granite_fp32_fill_opt_in_implemented", "Stage 7 research; Stage 8 scoped FP32 dual-prompt verification", "archived project validation"),
    CapabilityRecord("bf16-fp64-candidate", "pending", "Stage 9 rejected; Stage 10 localized, NO_PROMOTION", "archived project validation"),
    CapabilityRecord("bf16-projection-controls", "pending", "Stage 11 fixed four-step dual-projection control; Stage 12 single projections rejected", "archived project validation"),
    CapabilityRecord("bf16-mixed", "runner_pending", "Stage 13 fixed prompt: 54 tokens, 53 decode steps, common EOS", "archived project validation"),
    CapabilityRecord("historical-archive-audit", "stdlib_tools_implemented", "Stage 14 blocked archive references; Stage 15 bounded zero hits", "archived project validation"),
    CapabilityRecord("bp2-static-graph", "granite_fp32_static_graph_implemented", "Round 2-A PASS: FP32 dual prompt, 64 tokens, fill-on/off", "archived project validation"),
    CapabilityRecord("bp3-dual-track-bf16-v2", "not_migrated", "Round 2-B FAIL accepted as evidence; oracle 3/3, track 2 1/6, work paused", "archived project validation"),
    CapabilityRecord("bp1-fused-gemv", "granite_fp32_t1_decode_opt_in_implemented", "Round 2-C PASS: FP32 fill-off four-cell comparison, new Graph TPOT 11.073–11.520 ms/token", "archived project validation"),
)


@runtime_checkable
class RoutingViewProtocol(Protocol):
    """Structural contract for opt-in inference routing views (without eager inverse)."""

    topk_weights: Any
    topk_ids: Any
    flat_ids: Any
    flat_weights: Any
    flat_token: Any
    counts: Any
    offsets: Any
    sort_idx: Any

    def materialize_inverse(self) -> Any:
        """Compute inverse permutation on demand for diagnostics."""
        ...


@runtime_checkable
class MoEOutputProtocol(Protocol):
    """Structural contract for MoE layer functional outputs."""

    output: Any
    routing: Any
    expert_input: Any
