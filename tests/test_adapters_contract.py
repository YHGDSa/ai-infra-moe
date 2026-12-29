"""Pure-CPU contract tests for adapters and numeric/capability specs."""

from __future__ import annotations

import pytest

from ai_infra_moe.adapters import (
    ADAPTER_REGISTRY,
    AdapterStats,
    get_adapter_spec,
    list_adapters,
)
from ai_infra_moe.adapters.granite import set_backend
from ai_infra_moe.core.contracts import (
    CAPABILITY_MATRIX,
    DEFAULT_LOGIT_TOLERANCE,
    LogitTolerance,
    RuntimeNumericContract,
)


def test_adapter_registry_and_specs() -> None:
    assert list_adapters() == ("qwen15", "qwen3", "granite")
    q15 = get_adapter_spec("qwen15")
    q3 = get_adapter_spec("qwen3")
    gr = get_adapter_spec("granite")

    assert q15.has_shared_expert is True
    assert q15.routing_order == "softmax_then_topk"
    assert q3.has_shared_expert is False
    assert q3.supported_backends == ("triton", "native")
    assert gr.routing_order == "topk_then_softmax"
    assert gr.weight_layout == "packed_2i_gate_up"
    assert len(ADAPTER_REGISTRY) == 3

    with pytest.raises(KeyError):
        get_adapter_spec("unknown")


def test_granite_set_backend_resets_stats() -> None:
    class FakeWrapper:
        def __init__(self) -> None:
            self.backend = "official"
            self.resets = 0

        def reset_stats(self) -> None:
            self.resets += 1

    wrappers = [FakeWrapper(), FakeWrapper()]
    set_backend(wrappers, "triton")
    assert all(w.backend == "triton" and w.resets == 1 for w in wrappers)

    with pytest.raises(ValueError, match="unknown backend"):
        set_backend(wrappers, "invalid")


def test_adapter_stats_and_numeric_contracts() -> None:
    stats = AdapterStats(official_calls=3, token_rows=64)
    as_dict = stats.to_dict()
    assert as_dict["official_calls"] == 3
    assert as_dict["token_rows"] == 64
    assert "layout_F_calls" in as_dict

    assert DEFAULT_LOGIT_TOLERANCE == LogitTolerance(atol=0.1, rtol=0.03, relative_l2_limit=0.02)
    contract = RuntimeNumericContract()
    assert contract.cublas_workspace_config == ":4096:8"
    assert contract.allow_tf32 is False
    by_id = {record.id: record for record in CAPABILITY_MATRIX}
    assert by_id["bf16-triton"].implementation_status == "runner_pending"
    assert "failure" in by_id["bf16-triton"].historical_validation_status
