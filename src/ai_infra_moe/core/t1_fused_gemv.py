"""BP1 fixed two-kernel Fused GEMV with FP32 SiLU and Top-K-order merge."""
from functools import cache

from ai_infra_moe._compat import require_torch, require_triton


from types import MappingProxyType

SELECTED = MappingProxyType({"mode": "2kernel", "block_n": 16, "block_k_in": 256, "block_m": 8,
            "block_k_out": 256, "num_warps_in": 4, "num_warps_out": 4})


@cache
def _kernels(name):
    triton = require_triton(name)
    import triton.language as tl

    @triton.jit
    def t1_gate_up_silu_gemv_kernel(
        X,
        W_in,
        Ids,
        Act,
        H: tl.constexpr,
        I: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        k_idx = tl.program_id(1)

        expert_id = tl.load(Ids + k_idx).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < I

        acc_gate = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_N,), dtype=tl.float32)

        w_base = expert_id * (2 * I * H)
        for k0 in range(0, H, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < H
            mask_nk = mask_n[:, None] & mask_k[None, :]

            x_k = tl.load(X + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            w_gate = tl.load(
                W_in + w_base + offs_n[:, None] * H + offs_k[None, :],
                mask=mask_nk,
                other=0.0,
            ).to(tl.float32)
            w_up = tl.load(
                W_in + w_base + (I + offs_n[:, None]) * H + offs_k[None, :],
                mask=mask_nk,
                other=0.0,
            ).to(tl.float32)

            acc_gate += tl.sum(w_gate * x_k[None, :], axis=1)
            acc_up += tl.sum(w_up * x_k[None, :], axis=1)

        act = (acc_gate * tl.sigmoid(acc_gate)) * acc_up
        tl.store(Act + k_idx * I + offs_n, act.to(Act.dtype.element_ty), mask=mask_n)

    @triton.jit
    def t1_down_reduce_gemv_kernel(
        Act,
        W_out,
        Ids,
        Weights,
        Out,
        H: tl.constexpr,
        I: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < H

        acc_out = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for k_idx in tl.static_range(K):
            expert_id = tl.load(Ids + k_idx).to(tl.int64)
            route_w = tl.load(Weights + k_idx).to(tl.float32)
            w_base = expert_id * (H * I)

            acc_k = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for i0 in range(0, I, BLOCK_K):
                offs_i = i0 + tl.arange(0, BLOCK_K)
                mask_i = offs_i < I
                mask_mi = mask_m[:, None] & mask_i[None, :]

                a_i = tl.load(Act + k_idx * I + offs_i, mask=mask_i, other=0.0).to(tl.float32)
                w_mi = tl.load(
                    W_out + w_base + offs_m[:, None] * I + offs_i[None, :],
                    mask=mask_mi,
                    other=0.0,
                ).to(tl.float32)
                acc_k += tl.sum(w_mi * a_i[None, :], axis=1)

            acc_out += route_w * acc_k

        tl.store(Out + offs_m, acc_out.to(Out.dtype.element_ty), mask=mask_m)

    return t1_gate_up_silu_gemv_kernel, t1_down_reduce_gemv_kernel

def _launch(x, ids, weights, w_in, w_out, *, act_dtype=None):
    torch = require_torch("T=1 fused GEMV")
    triton = require_triton("T=1 fused GEMV")
    gate_up, down_reduce = _kernels("T=1 fused GEMV")
    _, twice_i, h = w_in.shape
    i, k = twice_i // 2, ids.shape[-1]
    act = torch.empty((k, i), device=x.device, dtype=act_dtype or x.dtype)
    out = torch.empty((1, h), device=x.device, dtype=x.dtype)
    cfg = SELECTED
    gate_up[(triton.cdiv(i, cfg["block_n"]), k)](x.view(h), w_in, ids.view(k), act,
                                     H=h, I=i, BLOCK_N=cfg["block_n"], BLOCK_K=cfg["block_k_in"], num_warps=cfg["num_warps_in"])
    down_reduce[(triton.cdiv(h, cfg["block_m"]),)](act, w_out, ids.view(k), weights.view(k), out.view(h),
                                      H=h, I=i, K=k, BLOCK_M=cfg["block_m"], BLOCK_K=cfg["block_k_out"], num_warps=cfg["num_warps_out"])
    return out


def validate_inputs(x, ids, weights, w_in, w_out):
    torch = require_torch("T=1 fused GEMV")
    if torch.is_grad_enabled():
        raise RuntimeError("T=1 fused GEMV requires torch.no_grad()")
    tensors = (x, ids, weights, w_in, w_out)
    if not x.is_cuda or any(t.device != x.device for t in tensors):
        raise ValueError("all tensors must be on the same CUDA device")
    if (x.dtype not in (torch.float32, torch.bfloat16) or weights.dtype != x.dtype
            or w_in.dtype != w_out.dtype or
            (w_in.dtype != x.dtype and (x.dtype, w_in.dtype) != (torch.float32, torch.bfloat16))):
        raise ValueError("unsupported dtype combination; route weights must match activations and expert weights must match each other")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expert IDs must have integer dtype")
    if not all(t.is_contiguous() for t in tensors):
        raise ValueError("all tensors must be contiguous")
    if x.ndim != 2 or x.shape[0] != 1 or w_in.ndim != 3 or w_out.ndim != 3:
        raise ValueError("expected x[1,H], w_in[E,2I,H], w_out[E,H,I]")
    experts, twice_i, hidden = w_in.shape
    if (not min(experts, hidden, twice_i) or twice_i % 2 or x.shape[1] != hidden
            or w_out.shape != (experts, hidden, twice_i // 2)):
        raise ValueError("incompatible expert weight dimensions")
    if ids.ndim != 2 or ids.shape[0] != 1 or weights.shape != ids.shape or not 1 <= ids.shape[1] <= experts:
        raise ValueError("expected ids/weights [1,K] with 1 <= K <= E")
    if not bool(((ids >= 0) & (ids < experts)).all().item()):
        raise ValueError("expert IDs must be in [0, E)")


def t1_fused_gemv(x, ids, weights, w_in, w_out, *, act_dtype=None):
    """Checked API. Range validation synchronizes before any indirect device load."""
    torch = require_torch("T=1 fused GEMV")
    validate_inputs(x, ids, weights, w_in, w_out)
    if act_dtype not in (None, x.dtype, torch.float32):
        raise ValueError("intermediate dtype must match input or be FP32")
    with torch.cuda.device(x.device):
        return _launch(x, ids, weights, w_in, w_out, act_dtype=act_dtype)


def _routed_decode(ref, hidden):
    """Private Graph-safe path. IDs originate only from this layer's same-device Top-K."""
    torch = require_torch("T=1 fused GEMV")
    if torch.is_grad_enabled() or ref.training:
        raise RuntimeError("decode requires eval() and torch.no_grad()")
    if hidden.ndim != 3 or hidden.shape[:2] != (1, 1):
        raise ValueError("decode requires hidden[1,1,H]")
    x = hidden.reshape(1, hidden.shape[-1]).contiguous()
    w_in, w_out = ref.input_linear.weight, ref.output_linear.weight
    if (not x.is_cuda or x.device != w_in.device or x.device != w_out.device
            or w_in.dtype != w_out.dtype or w_in.dtype not in (torch.float32, torch.bfloat16)
            or x.dtype != torch.float32
            or not w_in.is_contiguous() or not w_out.is_contiguous()):
        raise ValueError("decode needs same-device contiguous FP32 activations and matching FP32 or BF16 weights")
    logits = ref.router.layer(x).float()
    if logits.shape[-1] != w_in.shape[0] or logits.shape[-1] != w_out.shape[0]:
        raise ValueError("Router and expert weight counts disagree")
    selected, ids = logits.topk(ref.router.top_k, dim=-1)
    weights = selected.softmax(-1).to(x.dtype)
    out = _launch(x, ids, weights, w_in, w_out)
    return out.reshape(hidden.shape), logits
