"""Offline, opt-in FP32 Granite generation."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from ai_infra_moe._compat import require_torch, require_transformers


def run_generate_optin(
    *,
    model_dir: Path | None = None,
    empty_fill: str = "on",
    prompt: str = "Hello, please introduce yourself.",
    max_new_tokens: int = 64,
    output_dir: Path | None = None,
    decode_kernel: str = "triton",
    expert_weight_dtype: str = "fp32",
    use_cuda_graph: bool = False,
    cache_dir: Path | None = None,
) -> dict:
    """Load a verified checkpoint and generate with an explicitly chosen decode path."""
    if empty_fill not in ("on", "off"):
        raise ValueError("empty_fill must be 'on' or 'off'")
    if not 2 <= max_new_tokens <= 128:
        raise ValueError("use 2..128 new tokens")
    if decode_kernel not in ("triton", "t1_gemv"):
        raise ValueError("decode_kernel must be triton or t1_gemv")
    require_torch("generate-optin")
    require_transformers("generate-optin")
    if model_dir is None:
        raise ValueError("--model-dir must point to the local verified Granite checkpoint")
    from ai_infra_moe.runners.granite_model import load_fp32
    from ai_infra_moe.runners.granite_static_graph import GraniteStaticGraphRunner, memory_snapshot

    startup = perf_counter()
    model, tokenizer, _, provenance = load_fp32(
        model_dir, decode_kernel=decode_kernel, fill=empty_fill == "on", cache_dir=cache_dir,
        expert_weight_dtype=expert_weight_dtype)
    load_ms = (perf_counter() - startup) * 1000
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True)
    ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    runner = GraniteStaticGraphRunner(model, use_cuda_graph=use_cuda_graph, expert_weight_dtype=expert_weight_dtype)
    result = runner.generate(ids, max_new_tokens=max_new_tokens)
    payload = {"status": "completed", "dtype": "float32", "runner": "static_graph" if use_cuda_graph else "static_eager",
               "decode_kernel": decode_kernel, "empty_fill": empty_fill, "input_ids": ids[0].tolist(),
               "expert_weight_dtype": expert_weight_dtype,
               "output_text": tokenizer.decode(result.token_ids, skip_special_tokens=True),
               "load_ms": load_ms, "checkpoint": provenance, "after": memory_snapshot(model.device), **asdict(result)}
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "receipt.json").open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return payload
