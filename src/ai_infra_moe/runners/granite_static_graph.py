"""Opt-in FP32 Granite greedy decode with one StaticCache and fixed graph buffers."""
from dataclasses import dataclass
from time import perf_counter

from ai_infra_moe._compat import require_torch, require_transformers
from ai_infra_moe.adapters.granite import statistics


class CapacityError(ValueError):
    """The requested prompt or write would exceed cache capacity."""


def check_span(start, length, capacity):
    if start < 0 or length < 1 or start + length > capacity:
        raise CapacityError(f"cache span [{start}, {start + length}) outside [0, {capacity})")


def memory_snapshot(device):
    torch = require_torch("CUDA memory snapshot")
    free, total = torch.cuda.mem_get_info(device)
    return {"free_bytes": free, "total_bytes": total, "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device), "zero_free_boundary": free == 0,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


@dataclass(frozen=True)
class GenerationResult:
    token_ids: list[int]
    stop_reason: str
    replay_steps: int
    ttft_ms: float
    runner_tpot_ms: float | None
    capture_setup_ms: float
    adapter_stats_before: dict
    adapter_stats_after: dict


class GraniteStaticGraphRunner:
    """Batch-one, unpadded FP32 Granite inference. Use one runner per CUDA stream."""

    def __init__(self, model, *, capacity=256, use_cuda_graph=False, expert_weight_dtype="fp32"):
        torch = require_torch("Granite StaticCache")
        hf = require_transformers("Granite StaticCache")
        if hf.__version__ != "4.51.3":
            raise RuntimeError("Granite StaticCache requires transformers==4.51.3")
        from transformers.cache_utils import StaticCache

        try:
            device, dtype = next((p.device, p.dtype) for p in model.parameters())
        except StopIteration:
            raise ValueError("expected a loaded Granite model") from None
        if (model.training or model.config.model_type != "granitemoe"
                or device.type != "cuda" or dtype != torch.float32):
            raise ValueError("expected an eval FP32 CUDA Granite model")
        if type(capacity) is not int or not 1 <= capacity <= model.config.max_position_embeddings:
            raise ValueError("capacity must fit the model's positional limit")
        from ai_infra_moe.adapters.granite import GraniteAdapter

        self.wrappers = tuple(layer.block_sparse_moe for layer in model.model.layers)
        if not self.wrappers or not all(isinstance(w, GraniteAdapter) and w.backend == "triton"
                                        for w in self.wrappers):
            raise ValueError("install the package GraniteAdapter with backend='triton' first")
        if expert_weight_dtype not in ("fp32", "bf16") or any(
                w.expert_weight_dtype != expert_weight_dtype for w in self.wrappers):
            raise ValueError("runner expert_weight_dtype must match all installed Granite adapters")
        self.expert_weight_dtype = expert_weight_dtype
        self.decode_kernels = tuple(w.decode_kernel for w in self.wrappers)
        self.use_cuda_graph = use_cuda_graph
        self.model, self.torch, self.device, self.capacity = model, torch, device, capacity
        self.cache = StaticCache(config=model.config, max_batch_size=1,
                                 max_cache_len=capacity, device=device, dtype=dtype)
        self.ids = torch.zeros((1, 1), dtype=torch.long, device=device)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        self.keys = torch.arange(capacity, device=device).view(1, 1, 1, capacity)
        self.mask = torch.empty(self.keys.shape, device=device, dtype=dtype)
        self.blocked = torch.empty_like(self.mask, dtype=torch.bool)
        self.mask_value = torch.finfo(dtype).min
        self.graph = None
        self.captured = None

    def _prefill(self, ids):
        length = ids.shape[-1]
        check_span(0, length, self.capacity)
        self.cache.reset()
        pos = self.torch.arange(length, device=self.device)
        blocked = self.keys > pos.view(1, 1, -1, 1)
        mask = self.torch.zeros(blocked.shape, device=self.device, dtype=self.torch.float32)
        mask.masked_fill_(blocked, self.mask_value)
        for wrapper in self.wrappers:
            wrapper.decode_kernel = "triton"
        try:
            logits = self.model(input_ids=ids, position_ids=pos.unsqueeze(0), cache_position=pos,
                                attention_mask=mask, past_key_values=self.cache, use_cache=True).logits[:, -1]
        finally:
            for wrapper, kernel in zip(self.wrappers, self.decode_kernels):
                wrapper.decode_kernel = kernel
        return logits, logits.argmax(-1, keepdim=True)

    def _prepare(self, token, pos):
        check_span(pos, 1, self.capacity)
        self.ids.copy_(token)
        self.pos.fill_(pos)
        self.torch.gt(self.keys, self.pos, out=self.blocked)
        self.mask.zero_().masked_fill_(self.blocked, self.mask_value)

    def _forward(self):
        logits = self.model(input_ids=self.ids, attention_mask=self.mask, cache_position=self.pos,
                            position_ids=self.pos.unsqueeze(0), past_key_values=self.cache,
                            use_cache=True).logits[:, -1]
        return logits, logits.argmax(-1, keepdim=True)

    def _step(self, token, pos):
        self._prepare(token, pos)
        if self.graph is not None:
            self.graph.replay()
            return self.captured
        return self._forward()

    def _capture(self, ids):
        torch = self.torch
        _, first = self._prefill(ids)
        self._prepare(first, ids.shape[-1])
        current = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward()
        current.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = self._forward()
        torch.cuda.synchronize(self.device)
        self.captured = captured
        self.graph = graph

    def generate(self, input_ids, *, max_new_tokens=64):
        """Generate greedy IDs until model EOS or the requested budget."""
        torch = self.torch
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.dtype != torch.long or input_ids.device != self.device:
            raise ValueError("expected one unpadded [1, T] long input on the model device")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        length = input_ids.shape[-1]
        check_span(0, length, self.capacity)
        check_span(0, length + max_new_tokens - 1, self.capacity)
        if self.model.training or any(w.backend != "triton" or w.decode_kernel != k
                                      or w.expert_weight_dtype != self.expert_weight_dtype
                                      for w, k in zip(self.wrappers, self.decode_kernels)):
            raise RuntimeError("model eval mode and runner kernel configuration must stay fixed")
        eos_value = self.model.generation_config.eos_token_id
        eos = {eos_value} if isinstance(eos_value, int) else set(eos_value or ())
        with torch.cuda.device(self.device), torch.no_grad():
            limits = torch.aminmax(input_ids)
            if int(limits.min.item()) < 0 or int(limits.max.item()) >= self.model.config.vocab_size:
                raise ValueError("input token IDs must be inside the model vocabulary")
            torch.cuda.synchronize(self.device)
            capture_ms = 0.
            if self.use_cuda_graph and self.graph is None and max_new_tokens > 1:
                start = perf_counter()
                self._capture(input_ids)
                capture_ms = (perf_counter() - start) * 1000
            before = statistics(self.wrappers)
            start = perf_counter()
            _, token = self._prefill(input_ids)
            ids = [int(token.item())]
            first = perf_counter()
            while len(ids) < max_new_tokens and ids[-1] not in eos:
                _, token = self._step(token, length + len(ids) - 1)
                ids.append(int(token.item()))
            decode_steps = len(ids) - 1
            tpot = (perf_counter() - first) * 1000 / decode_steps if decode_steps else None
            return GenerationResult(ids, "eos" if ids[-1] in eos else "token_budget",
                                    decode_steps if self.graph is not None else 0, (first - start) * 1000,
                                    tpot, capture_ms, before, statistics(self.wrappers))
