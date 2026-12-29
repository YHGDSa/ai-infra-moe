"""Qwen3-MoE single-block adapter prototype.

Legacy source: ``stage3/qwen3_adapter.py``.
"""

from __future__ import annotations

from typing import Any

from ai_infra_moe._compat import UnimplementedFeatureError, require_torch
from ai_infra_moe.adapters.base import ADAPTER_REGISTRY

QWEN3_SPEC = ADAPTER_REGISTRY["qwen3"]


def pack_and_share(reference: Any, device: str = "cuda", **kwargs: Any) -> Any:
    """Pack CPU reference weights into CUDA buffers without duplicate GPU peak."""
    require_torch("qwen3.pack_and_share")
    raise UnimplementedFeatureError("adapters.qwen3.pack_and_share")
