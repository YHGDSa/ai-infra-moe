"""Pure-CPU unit tests for ai_infra_moe.core.config.MoEConfig."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import pytest

from ai_infra_moe.core.config import MoEConfig


def test_default_config_and_shapes() -> None:
    cfg = MoEConfig()
    assert cfg.num_experts == 8
    assert cfg.hidden_size == 64
    assert cfg.intermediate_size == 128
    assert cfg.top_k == 2
    assert cfg.norm_topk_prob is True
    assert cfg.activation == "swiglu"
    assert cfg.router_param_shape() == (8, 64)
    assert cfg.expert_param_shapes() == {
        "gate_proj": (8, 128, 64),
        "up_proj": (8, 128, 64),
        "down_proj": (8, 64, 128),
    }
    assert cfg.num_parameters() == 8 * 64 + 8 * (2 * 128 * 64 + 64 * 128)


def test_config_is_frozen() -> None:
    cfg = MoEConfig()
    with pytest.raises(FrozenInstanceError):
        cfg.num_experts = 16  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_experts": 0},
        {"hidden_size": 0},
        {"intermediate_size": -1},
        {"top_k": 0},
        {"num_experts": 4, "top_k": 5},
        {"activation": "gelu"},
    ],
)
def test_invalid_config_raises(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        MoEConfig(**kwargs)  # type: ignore[arg-type]
