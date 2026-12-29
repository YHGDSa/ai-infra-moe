"""Unified adapter contracts and static model-family registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

RoutingSoftmaxOrder = Literal["softmax_then_topk", "topk_then_softmax"]
WeightPackingLayout = Literal["separate_expert_linears_aliased", "packed_2i_gate_up"]


@dataclass(frozen=True)
class AdapterSpec:
    """Static architectural and validation contract for a supported MoE model family."""

    family: str
    model_type: str
    routing_order: RoutingSoftmaxOrder
    has_shared_expert: bool
    weight_layout: WeightPackingLayout
    supported_backends: tuple[str, ...]
    default_backend: str
    implementation_status: str
    historical_validation_status: str
    legacy_source: str


@dataclass
class AdapterStats:
    """Per-layer execution counters matching ``stage4/granite_adapter.py``."""

    official_calls: int = 0
    triton_calls: int = 0
    single_token_calls: int = 0
    multi_token_calls: int = 0
    token_rows: int = 0
    grouped_projection_calls: int = 0
    layout_f_calls: int = 0
    layout_d_calls: int = 0
    extra: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, int]:
        data = {
            "official_calls": self.official_calls,
            "triton_calls": self.triton_calls,
            "single_token_calls": self.single_token_calls,
            "multi_token_calls": self.multi_token_calls,
            "token_rows": self.token_rows,
            "grouped_projection_calls": self.grouped_projection_calls,
            "layout_F_calls": self.layout_f_calls,
            "layout_D_calls": self.layout_d_calls,
        }
        data.update(self.extra)
        return data


ADAPTER_REGISTRY: dict[str, AdapterSpec] = {
    "qwen15": AdapterSpec(
        family="qwen15",
        model_type="qwen2_moe",
        routing_order="softmax_then_topk",
        has_shared_expert=True,
        weight_layout="separate_expert_linears_aliased",
        supported_backends=("triton",),
        default_backend="triton",
        implementation_status="not_migrated",
        historical_validation_status="single_layer_bf16_verified",
        legacy_source="moe_stage1/adapters/qwen2_moe_layer.py",
    ),
    "qwen3": AdapterSpec(
        family="qwen3",
        model_type="qwen3_moe",
        routing_order="softmax_then_topk",
        has_shared_expert=False,
        weight_layout="separate_expert_linears_aliased",
        supported_backends=("triton", "native"),
        default_backend="triton",
        implementation_status="not_migrated",
        historical_validation_status="single_layer_bf16_fp16_verified",
        legacy_source="stage3/qwen3_adapter.py",
    ),
    "granite": AdapterSpec(
        family="granite",
        model_type="granitemoe",
        routing_order="topk_then_softmax",
        has_shared_expert=False,
        weight_layout="packed_2i_gate_up",
        supported_backends=("official", "triton"),
        default_backend="official",
        implementation_status="fp32_triton_t1_gemv_static_graph",
        historical_validation_status="fp32_scoped_verified_bf16_mixed_fixed_prompt",
        legacy_source="stage4/granite_adapter.py",
    ),
}


def list_adapters() -> tuple[str, ...]:
    """Return registered adapter family identifiers in deterministic order."""
    return tuple(ADAPTER_REGISTRY.keys())


def get_adapter_spec(family: str) -> AdapterSpec:
    """Look up an ``AdapterSpec`` by family key or raise ``KeyError``."""
    if family not in ADAPTER_REGISTRY:
        raise KeyError(f"Unknown adapter family {family!r}; available: {list_adapters()}")
    return ADAPTER_REGISTRY[family]
