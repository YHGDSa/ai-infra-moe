"""Qwen1.5-MoE (``Qwen2MoeSparseMoeBlock``) adapter prototype.

Legacy source: ``moe_stage1/adapters/qwen2_moe_layer.py``.
"""

from __future__ import annotations

from typing import Any

from ai_infra_moe._compat import UnimplementedFeatureError, require_torch
from ai_infra_moe.adapters.base import ADAPTER_REGISTRY

QWEN15_SPEC = ADAPTER_REGISTRY["qwen15"]


def pack_and_share(reference: Any, device: str = "cuda") -> Any:
    """Pack per-expert weights into contiguous buffers aliased back to ``reference``."""
    require_torch("qwen15.pack_and_share")
    raise UnimplementedFeatureError("adapters.qwen15.pack_and_share")
