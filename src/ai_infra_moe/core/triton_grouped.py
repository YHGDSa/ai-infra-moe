"""Frozen grouped projection and expert histogram kernels, lazily loaded."""
from functools import cache

from ai_infra_moe._compat import require_torch, require_triton


@cache
def _kernels(name):
    tr = require_triton(name)
    import triton.language as tl

    @tr.jit
    def _linear(X, W, O, Y, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # Compact variable-length tile space: locate expert entirely on device.
        tile = tl.program_id(0)
        col = tl.program_id(1) * BN + tl.arange(0, BN)
        base = 0
        for e in range(E):
            start = tl.load(O + e).to(tl.int32)
            end = tl.load(O + e + 1).to(tl.int32)
            tiles = tl.cdiv(end - start, BM)
            if (tile >= base) & (tile < base + tiles):
                row = start + (tile - base) * BM + tl.arange(0, BM)
                kk = tl.arange(0, BK)
                acc = tl.full((BM, BN), 0, tl.float32)
                for k in range(tl.cdiv(H, BK)):
                    ix = k * BK + kk
                    a = tl.load(X + row[:, None] * H + ix[None, :],
                                (row[:, None] < end) & (ix[None, :] < H), 0)
                    b = tl.load(W + e * D * H + col[None, :] * H + ix[:, None],
                                (col[None, :] < D) & (ix[:, None] < H), 0)
                    if X.dtype.element_ty == tl.float32:
                        b = b.to(tl.float32)
                    acc += tl.dot(a, b, input_precision="ieee")
                tl.store(Y + row[:, None] * D + col[None, :], acc,
                         (row[:, None] < end) & (col[None, :] < D))
            base += tiles

    @tr.jit
    def _build(IDS,C,O,N:tl.constexpr,E:tl.constexpr,S:tl.constexpr,
               B:tl.constexpr,EB:tl.constexpr):
        p=tl.arange(0,B)
        ids=tl.load(IDS+p*S,p<N,0).to(tl.int32)
        counts=tl.histogram(ids,EB,mask=p<N)
        q=tl.arange(0,EB)
        prefix=tl.cumsum(counts,0)
        tl.store(C+q,counts.to(tl.int64),q<E)
        tl.store(O+q,(prefix-counts).to(tl.int64),q<E)
        tl.store(O+E,N)

    return _linear, _build

def segment_matmul(x, offsets, weight):
    """[N,H] @ [E,D,H].T; FP32 accumulation, output in input dtype.

    Trusted offsets: monotone, offsets[0]=0, offsets[-1]=N. No host reads.
    """
    torch = require_torch("Triton grouped projection")
    tr = require_triton("Triton grouped projection")
    if x.ndim != 2 or weight.ndim != 3 or offsets.ndim != 1:
        raise ValueError("expected x[N,H], weight[E,D,H], offsets[E+1]")
    if not x.is_cuda or weight.device != x.device or offsets.device != x.device:
        raise ValueError("all tensors must be on the same CUDA device")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32) or (
            weight.dtype != x.dtype and (x.dtype, weight.dtype) != (torch.float32, torch.bfloat16)):
        raise ValueError("unsupported dtype combination; use matching dtypes or FP32 activation with BF16 weights")
    if offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError("integer offsets required")
    if not all(t.is_contiguous() for t in (x, offsets, weight)):
        raise ValueError("contiguous tensors required")
    e, d, h = weight.shape
    if x.shape[1] != h or offsets.numel() != e + 1:
        raise ValueError("incompatible dimensions")
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise RuntimeError("Triton path is inference-only; use torch.no_grad()")
    n = x.shape[0]
    if max(n, e * d * h, n * d, n * h) >= 2**31:
        raise ValueError("this initial kernel requires 32-bit indexable tensors")
    y = torch.empty((n, d), device=x.device, dtype=x.dtype)
    if n:
        # sum ceil(count/BM) <= floor(N/BM)+E, includes empty experts.
        _linear, _ = _kernels("grouped projections and counts")
        _linear[(n // 32 + e, tr.cdiv(d, 64))](
            x, weight, offsets, y, n, h, d, e, 32, 64, 32)
    return y


def grouped_expert_ffn(x, offsets, gate, up, down):
    F = require_torch("Triton grouped FFN").nn.functional
    return segment_matmul(F.silu(segment_matmul(x, offsets, gate)) *
                          segment_matmul(x, offsets, up), offsets, down)


def build_counts_offsets(ids,experts):
    """Trusted internal Top-K IDs; bounded experiment N<=4096, 1<=E<=128.

    Returns int64 counts[E], offsets[E+1]. External ID range validation remains
    in the unchanged public routing API; this private-path primitive trusts it.
    """
    torch = require_torch("Triton expert counts and offsets")
    triton = require_triton("Triton expert counts and offsets")
    if ids.ndim!=1 or not ids.is_cuda or ids.dtype not in (torch.int32,torch.int64):
        raise ValueError('expected one-dimensional CUDA integer IDs')
    n=ids.numel()
    if not 1<=experts<=128 or n>4096:
        raise ValueError('prototype supports E=1..128 and N<=4096')
    c=torch.empty(experts,device=ids.device,dtype=torch.long)
    o=torch.empty(experts+1,device=ids.device,dtype=torch.long)
    _, _build = _kernels("grouped projections and counts")
    _build[(1,)](ids,c,o,n,experts,ids.stride(0),max(32,triton.next_power_of_2(n)),
                 triton.next_power_of_2(experts))
    return c,o
