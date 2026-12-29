"""Granite MoE adapter with frozen Triton dispatch and an explicit FP32 decode opt-in."""
from functools import cache

from ai_infra_moe._compat import require_torch
from ai_infra_moe.adapters.base import ADAPTER_REGISTRY
from ai_infra_moe.core.permute import permute_tokens, unpermute_tokens
from ai_infra_moe.core.routing import compute_expert_offsets, flatten_routing
from ai_infra_moe.core.t1_fused_gemv import _routed_decode
from ai_infra_moe.core.triton_grouped import build_counts_offsets, segment_matmul

GRANITE_SPEC = ADAPTER_REGISTRY["granite"]


@cache
def _adapter_type():
    torch = require_torch("GraniteAdapter")
    nn = torch.nn

    class GraniteAdapter(nn.Module):
        def __init__(self, reference, backend="official", *, decode_kernel="triton", expert_weight_dtype="fp32"):
            super().__init__()
            if backend not in ("official", "triton"):
                raise ValueError("backend must be official or triton")
            weights = (reference.router.layer.weight, reference.input_linear.weight,
                       reference.output_linear.weight)
            first = weights[0]
            if not first.is_cuda or first.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                raise ValueError("CUDA FP32/BF16/FP16 reference required")
            if expert_weight_dtype not in ("fp32", "bf16"):
                raise ValueError("expert_weight_dtype must be fp32 or bf16")
            mixed = expert_weight_dtype == "bf16"
            if mixed and (first.dtype != torch.float32 or backend == "official"):
                raise ValueError("BF16 expert storage requires the Triton backend and an FP32 router")
            expected = torch.bfloat16 if mixed else first.dtype
            if (any(w.device != first.device or not w.is_contiguous() for w in weights)
                    or any(w.dtype != expected for w in weights[1:])):
                raise ValueError("expert dtype or CUDA device/layout does not match the configured path")
            e, h = first.shape
            i = reference.hidden_size
            if weights[1].shape != (e, 2 * i, h) or weights[2].shape != (e, h, i):
                raise ValueError("incompatible Granite expert weights")
            if not 1 <= reference.router.top_k <= e:
                raise ValueError("invalid expert count/top-k")
            if decode_kernel not in ("triton", "t1_gemv"):
                raise ValueError("decode_kernel must be triton or t1_gemv")
            if decode_kernel == "t1_gemv" and first.dtype != torch.float32:
                raise ValueError("T=1 GEMV decode requires FP32 Granite weights")
            self.decode_kernel = decode_kernel
            self.expert_weight_dtype = expert_weight_dtype
            self.reference = reference
            self.backend = backend
            self.reset_stats()

        def reset_stats(self):
            self.stats = {"official_calls": 0, "triton_calls": 0,
                          "single_token_calls": 0, "multi_token_calls": 0,
                          "token_rows": 0, "grouped_projection_calls": 0,
                          "layout_F_calls": 0, "layout_D_calls": 0, "fused_calls": 0}

        def forward(self, hidden_states):
            if torch.is_grad_enabled() or self.training:
                raise RuntimeError("inference requires eval() and torch.no_grad()")
            weight = self.reference.input_linear.weight
            if hidden_states.ndim != 3 or hidden_states.shape[-1] != weight.shape[-1]:
                raise ValueError("expected hidden states [B,S,H]")
            if hidden_states.device != weight.device or hidden_states.dtype != self.reference.router.layer.weight.dtype:
                raise ValueError("input must match the CUDA router device and activation dtype")
            if self.backend not in ("official", "triton"):
                raise ValueError("unknown backend")
            n = hidden_states.shape[0] * hidden_states.shape[1]
            if self.backend == "official":
                if self.expert_weight_dtype == "bf16":
                    raise ValueError("Official backend is unsupported with BF16 expert storage")
                result = self.reference(hidden_states)
            elif n == 1 and self.decode_kernel == "t1_gemv":
                result = _routed_decode(self.reference, hidden_states)
                self.stats["fused_calls"] += 1
                self.stats["grouped_projection_calls"] += 2
            else:
                result = self._triton(hidden_states)
            self.stats[self.backend + "_calls"] += 1
            self.stats["token_rows"] += n
            if n == 1:
                self.stats["single_token_calls"] += 1
            elif n > 1:
                self.stats["multi_token_calls"] += 1
            return result

        def _triton(self, hidden_states):
            x = hidden_states.reshape(-1, hidden_states.shape[-1])
            ref = self.reference
            # Granite contract: cast logits to FP32, top-k logits, softmax only
            # selected logits, then cast probabilities back to the hidden dtype.
            logits = ref.router.layer(x).float()
            selected, ids = logits.topk(ref.router.top_k, dim=1)
            weights = selected.softmax(dim=1).to(x.dtype)
            flat_ids, tokens = flatten_routing(ids)
            experts = ref.router.num_experts
            if flat_ids.numel() <= 4096 and experts <= 128:
                _, offsets = build_counts_offsets(flat_ids, experts)
                self.stats["layout_F_calls"] += 1
            else:
                counts = torch.zeros(experts, device=flat_ids.device, dtype=torch.long).scatter_add_(
                    0, flat_ids, torch.ones_like(flat_ids, dtype=torch.long))
                offsets = compute_expert_offsets(counts)
                self.stats["layout_D_calls"] += 1
            # Match the official sort rather than changing accumulation ordering.
            order = flat_ids.sort(0).indices
            expert_input = permute_tokens(x, tokens, order)
            projected = segment_matmul(expert_input, offsets, ref.input_linear.weight)
            gate, up = projected.chunk(2, dim=-1)
            activated = ref.activation(gate) * up
            output = segment_matmul(activated, offsets, ref.output_linear.weight)
            weighted = output * weights.flatten().index_select(0, order).unsqueeze(-1)
            merged = unpermute_tokens(weighted, tokens, order, len(x))
            if len(expert_input):
                self.stats["grouped_projection_calls"] += 2
            return merged.reshape(hidden_states.shape), logits

    GraniteAdapter.__qualname__ = "GraniteAdapter"
    return GraniteAdapter


def __getattr__(name):
    if name == "GraniteAdapter":
        return _adapter_type()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def install(model, backend="official", *, decode_kernel="triton", expert_weight_dtype="fp32"):
    """Wrap all MoE blocks in place, retaining original Parameter identities."""
    GraniteAdapter = _adapter_type()
    if model.config.model_type != "granitemoe" or model.config.hidden_act != "silu":
        raise ValueError("this adapter supports Granite MoE with SiLU only")
    if any(isinstance(layer.block_sparse_moe, GraniteAdapter) for layer in model.model.layers):
        raise ValueError("adapters are already installed")
    wrappers = [GraniteAdapter(layer.block_sparse_moe, backend, decode_kernel=decode_kernel,
                               expert_weight_dtype=expert_weight_dtype).eval() for layer in model.model.layers]
    for layer, wrapper in zip(model.model.layers, wrappers):
        layer.block_sparse_moe = wrapper
    return wrappers


def set_backend(wrappers, backend):
    if backend not in ("official", "triton"):
        raise ValueError("unknown backend")
    wrappers = tuple(wrappers)
    if backend == "official" and any(getattr(w, "expert_weight_dtype", "fp32") == "bf16" for w in wrappers):
        raise ValueError("Official backend is unsupported with BF16 expert storage")
    for wrapper in wrappers:
        wrapper.backend = backend
        wrapper.reset_stats()


def statistics(wrappers):
    return {"layers": len(wrappers), "per_layer": [dict(w.stats) for w in wrappers],
            "totals": {key: sum(w.stats[key] for w in wrappers) for key in wrappers[0].stats}}
