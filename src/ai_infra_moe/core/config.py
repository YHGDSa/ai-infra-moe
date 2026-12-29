"""MoE configuration definition.

Migrated from ``moe_stage1/moe/config.py`` without altering parameter validation
or shape calculation semantics.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MoEConfig:
    """Configuration for a Mixture-of-Experts FFN layer.

    Attributes:
        num_experts: Number of experts ``E``.
        hidden_size: Hidden dimension ``H``.
        intermediate_size: Per-expert FFN intermediate dimension ``I``.
        top_k: Active experts per token ``K`` (must satisfy ``1 <= top_k <= num_experts``).
        norm_topk_prob: Whether to renormalize the selected Top-K probabilities to sum to 1.
            Softmax is always applied over all experts before Top-K selection.
        activation: Activation function name (currently only ``"swiglu"``).
    """

    num_experts: int = 8
    hidden_size: int = 64
    intermediate_size: int = 128
    top_k: int = 2
    norm_topk_prob: bool = True
    activation: str = "swiglu"

    def __post_init__(self) -> None:
        if self.num_experts < 1:
            raise ValueError(f"num_experts must be >= 1, got {self.num_experts}")
        if self.hidden_size < 1 or self.intermediate_size < 1:
            raise ValueError(
                "hidden_size / intermediate_size must be positive, got "
                f"H={self.hidden_size}, I={self.intermediate_size}"
            )
        if not (1 <= self.top_k <= self.num_experts):
            raise ValueError(
                f"top_k must be in [1, num_experts], got top_k={self.top_k}, "
                f"num_experts={self.num_experts}"
            )
        if self.activation != "swiglu":
            raise ValueError(
                f"Only swiglu activation is supported, got {self.activation!r}"
            )

    def expert_param_shapes(self) -> dict[str, tuple[int, int, int]]:
        """Return expected packed expert tensor shapes (gate/up [E, I, H], down [E, H, I])."""
        e, h, i = self.num_experts, self.hidden_size, self.intermediate_size
        return {
            "gate_proj": (e, i, h),
            "up_proj": (e, i, h),
            "down_proj": (e, h, i),
        }

    def router_param_shape(self) -> tuple[int, int]:
        """Return expected router weight shape ``[E, H]``."""
        return (self.num_experts, self.hidden_size)

    def num_parameters(self) -> int:
        """Total parameter count across router and three expert projections."""
        e, h, i = self.num_experts, self.hidden_size, self.intermediate_size
        router = e * h
        experts = e * (2 * i * h + h * i)
        return router + experts
