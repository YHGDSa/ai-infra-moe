import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import ai_infra_moe
from ai_infra_moe.adapters.granite import GraniteAdapter, set_backend
from ai_infra_moe.core.grouped import grouped_expert_ffn as cpu_ffn, segment_matmul as cpu_segment
from ai_infra_moe.core.t1_fused_gemv import SELECTED, t1_fused_gemv
from ai_infra_moe.core.triton_grouped import build_counts_offsets, grouped_expert_ffn, segment_matmul
from ai_infra_moe.runners.granite_model import InsufficientVRAMError, load_fp32
from ai_infra_moe.runners.granite_static_graph import CapacityError, GraniteStaticGraphRunner, memory_snapshot
from ai_infra_moe.runtime import configure_deterministic_runtime, configure_triton_env

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cuda
def external_paths(*names):
    values = [os.environ.get(name) for name in names]
    if not all(values):
        pytest.skip("external inputs require " + ", ".join(names))
    return tuple(Path(value) for value in values)


def record(name, value):
    path = os.environ.get("AI_INFRA_MOE_GPU_EVIDENCE")
    if path:
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        payload[name] = value
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@pytest.fixture(scope="module", autouse=True)
def runtime():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    settings = configure_triton_env(cache_dir=os.environ.get("TRITON_CACHE_DIR"))
    configure_deterministic_runtime(fill_uninitialized_memory=False)
    import triton
    record("runtime", {"package_path": ai_infra_moe.__file__, "torch": torch.__version__,
                       "triton": triton.__version__, "cuda": torch.version.cuda,
                       "device": torch.cuda.get_device_name(), "settings": settings,
                       "fill_uninitialized_memory": False, "deterministic": True, "tf32": False})


def test_grouped_and_histogram_vs_cpu():
    generator = torch.Generator().manual_seed(21)
    ids = torch.tensor([0, 0, 2, 2, 2, 3], dtype=torch.int64)
    counts, offsets = build_counts_offsets(ids.cuda(), 4)
    assert counts.tolist() == [2, 0, 3, 1] and offsets.tolist() == [0, 2, 2, 5, 6]
    x = torch.randn((6, 13), generator=generator)
    gate = torch.randn((4, 17, 13), generator=generator)
    up = torch.randn((4, 17, 13), generator=generator)
    down = torch.randn((4, 13, 17), generator=generator)
    with torch.no_grad():
        actual = segment_matmul(x.cuda(), offsets, gate.cuda())
        full = grouped_expert_ffn(x.cuda(), offsets, gate.cuda(), up.cuda(), down.cuda())
    torch.testing.assert_close(actual.cpu(), cpu_segment(x, offsets.cpu(), gate), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(full.cpu(), cpu_ffn(x, offsets.cpu(), gate, up, down), atol=1e-4, rtol=1e-4)


@pytest.fixture
def tensors():
    return [torch.randn((1, 4), device="cuda"), torch.tensor([[0, 1]], device="cuda"),
            torch.ones((1, 2), device="cuda"), torch.randn((2, 4, 4), device="cuda"),
            torch.randn((2, 4, 2), device="cuda")]


@pytest.mark.parametrize("bad_id", [-1, 2])
def test_range(tensors, bad_id):
    tensors[1][0, 0] = bad_id
    with torch.no_grad(), pytest.raises(ValueError, match=r"\[0, E\)"):
        t1_fused_gemv(*tensors)


@pytest.mark.parametrize("index,dtype,why", [(1, torch.float32, "integer"), (2, torch.bfloat16, "dtype"),
                                             (3, torch.bfloat16, "dtype"), (4, torch.float16, "dtype")])
def test_dtype(tensors, index, dtype, why):
    tensors[index] = tensors[index].to(dtype)
    with torch.no_grad(), pytest.raises(ValueError, match=why):
        t1_fused_gemv(*tensors)


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_mixed_devices(tensors, device):
    tensors[1] = tensors[1].cpu() if device == "cpu" else SimpleNamespace(device=torch.device(device))
    with torch.no_grad(), pytest.raises(ValueError, match="same CUDA device"):
        t1_fused_gemv(*tensors)


def test_no_grad_and_contiguity(tensors):
    with torch.enable_grad(), pytest.raises(RuntimeError, match="no_grad"):
        t1_fused_gemv(*tensors)
    tensors[3] = tensors[3].transpose(-1, -2)
    with torch.no_grad(), pytest.raises(ValueError, match="contiguous"):
        t1_fused_gemv(*tensors)


@pytest.mark.parametrize("activation,weight", [(torch.bfloat16, torch.float32),
                                                 (torch.float32, torch.float16),
                                                 (torch.float16, torch.bfloat16)])
def test_unsupported_mixed_dtypes(tensors, activation, weight):
    x, ids, route, wi, wo = tensors
    x, route, wi, wo = x.to(activation), route.to(activation), wi.to(weight), wo.to(weight)
    with torch.no_grad(), pytest.raises(ValueError, match="dtype"):
        t1_fused_gemv(x, ids, route, wi, wo)
    grouped_offsets = torch.tensor([0, 1, 1], device="cuda")
    with torch.no_grad(), pytest.raises(ValueError, match="dtype"):
        segment_matmul(x, grouped_offsets, wi)


def test_mixed_grouped_ragged_projection():
    x = torch.randn(5, 37, device="cuda")
    weight = torch.randn(3, 19, 37, device="cuda").bfloat16()
    offsets = torch.tensor([0, 2, 2, 5], device="cuda")
    with torch.no_grad():
        torch.testing.assert_close(segment_matmul(x, offsets, weight),
                                   segment_matmul(x, offsets, weight.float()), atol=0, rtol=0)


def test_real_layer_against_official_triton_and_cpu_fp64():
    fixture, workload, manifest = external_paths(
        "AI_INFRA_MOE_FIXTURE_PATH", "AI_INFRA_MOE_WORKLOAD_PATH", "AI_INFRA_MOE_FIXTURE_MANIFEST")
    from transformers.models.granitemoe.configuration_granitemoe import GraniteMoeConfig
    from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeMoE

    source_manifest = json.loads(manifest.read_text(encoding="utf-8"))
    from ai_infra_moe.evidence.verify import sha256_file
    hashes = {p.name: sha256_file(p) for p in (fixture, workload)}
    assert hashes[fixture.name] == source_manifest["fixture_sha256"]
    assert hashes[workload.name] == source_manifest["workloads_sha256"]
    data = torch.load(fixture, map_location="cpu", weights_only=True)
    h = torch.load(workload, map_location="cpu", weights_only=True)["decode_T1"].float().cuda()
    cfg = GraniteMoeConfig(hidden_size=data["hidden_size"], intermediate_size=data["intermediate_size"],
                           num_local_experts=data["num_experts"], num_experts_per_tok=data["top_k"], hidden_act="silu")
    ref = GraniteMoeMoE(cfg).eval()
    for module, key in ((ref.router.layer, "router_weight"), (ref.input_linear, "input_weight"),
                        (ref.output_linear, "output_weight")):
        module.weight = torch.nn.Parameter(data[key].float().cuda(), requires_grad=False)
    old = GraniteAdapter(ref, "triton").eval()
    fused = GraniteAdapter(ref, "triton", decode_kernel="t1_gemv").eval()
    assert list(SELECTED.values()) == ["2kernel", 16, 256, 8, 256, 4, 4]
    with torch.no_grad():
        x = h.reshape(1, -1)
        selected, ids = ref.router.layer(x).topk(ref.router.top_k, dim=-1)
        weights = selected.softmax(-1)
        official, prior = ref(h)[0], old(h)[0]
        wi, wo = ref.input_linear.weight, ref.output_linear.weight
        actual = t1_fused_gemv(x, ids, weights, wi, wo)
        ref64 = torch.zeros_like(x, device="cpu", dtype=torch.float64)
        for expert, w in zip(ids[0].tolist(), weights[0].cpu().double()):
            gate, up = (x.cpu().double() @ wi[expert].cpu().double().T).chunk(2, dim=-1)
            ref64 += w * ((torch.nn.functional.silu(gate) * up) @ wo[expert].cpu().double().T)
        rounded = ref64.float()
        refs = {"official": official.reshape_as(actual).cpu(), "triton": prior.reshape_as(actual).cpu(),
                "cpu_fp64_rounded": rounded}
        for expected in refs.values():
            torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(fused(h)[0].reshape_as(actual), actual, atol=0, rtol=0)
    with torch.no_grad():
        prior_paths = {(kernel, length): adapter(h.expand(1, length, -1).contiguous())[0]
                       for kernel, adapter in (("triton", old), ("t1_gemv", fused))
                       for length in (1, 5)}
        ref.input_linear.weight = torch.nn.Parameter(wi.bfloat16(), requires_grad=False)
        ref.output_linear.weight = torch.nn.Parameter(wo.bfloat16(), requires_grad=False)
        mixed = GraniteAdapter(ref, "triton", expert_weight_dtype="bf16").eval()
        with pytest.raises(ValueError, match="Official"):
            set_backend([mixed], "official")
        mixed_errors = {}
        for (kernel, length), prior_output in prior_paths.items():
            mixed.decode_kernel = kernel
            mixed_output = mixed(h.expand(1, length, -1).contiguous())[0]
            torch.testing.assert_close(mixed_output, prior_output, atol=.001, rtol=.0001)
            mixed_errors[f"{kernel}_{length}"] = float((mixed_output - prior_output).abs().max())
    record("real_layer", {"selected_config": dict(SELECTED), "fixture_sha256": hashes,
                          "mixed_vs_fp32_max_abs": mixed_errors,
                          "max_abs": {k: float((v - actual.cpu()).abs().max()) for k, v in refs.items()}})


def dynamic_token_ids(model, ids, budget):
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    mask = torch.ones_like(ids)
    eos_raw = model.generation_config.eos_token_id
    eos = {eos_raw} if isinstance(eos_raw, int) else set(eos_raw)
    trace = []
    with torch.no_grad():
        for _ in range(budget):
            logits = model(input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=True).logits[:, -1]
            ids = logits.argmax(dim=-1, keepdim=True)
            trace.append(int(ids.item()))
            if trace[-1] in eos:
                break
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
    return trace


def test_fp32_granite_end_to_end():
    model_dir, evidence_path = external_paths("AI_INFRA_MOE_MODEL_DIR", "AI_INFRA_MOE_INPUT_IDS_PATH")
    fixture = json.loads(evidence_path.read_text(encoding="utf-8"))
    before = memory_snapshot("cuda")
    try:
        model, _, wrappers, evidence = load_fp32(model_dir, fill=False)
    except InsufficientVRAMError as exc:
        record("full_model", {"status": "vram_blocked", "before": exc.snapshot, "required_bytes": exc.required_bytes})
        pytest.skip(str(exc))
    except torch.OutOfMemoryError as exc:
        record("full_model", {"status": "vram_blocked_during_load", "before": before,
                              "after": memory_snapshot("cuda"), "error": str(exc)})
        pytest.skip(str(exc))
    fixed = {key: fixture["input_ids"][key] for key in ("en", "eos")}
    inputs = {key: torch.tensor([ids], device="cuda") for key, ids in fixed.items()}
    expected = {}
    for backend in ("official", "triton"):
        set_backend(wrappers, backend)
        expected[backend] = {key: dynamic_token_ids(model, ids, 64 if key == "en" else 32)
                             for key, ids in inputs.items()}
    assert expected["official"] == expected["triton"]
    assert len(expected["official"]["en"]) == 64
    assert expected["official"]["eos"] == [10922, 32, 0]
    cells = {}
    for kernel in ("triton", "t1_gemv"):
        for wrapper in wrappers:
            wrapper.decode_kernel = kernel
        for graph in (False, True):
            runner = GraniteStaticGraphRunner(model, use_cuda_graph=graph)
            en = runner.generate(inputs["en"], max_new_tokens=64)
            eos = runner.generate(inputs["eos"], max_new_tokens=32)
            assert en.token_ids == expected["official"]["en"] and en.stop_reason == "token_budget"
            assert eos.token_ids == expected["official"]["eos"] and eos.stop_reason == "eos"
            assert (en.replay_steps, eos.replay_steps) == ((63, 2) if graph else (0, 0))
            if graph:
                assert en.adapter_stats_after["totals"]["fused_calls"] == en.adapter_stats_before["totals"]["fused_calls"]
            elif kernel == "t1_gemv":
                assert en.adapter_stats_after["totals"]["fused_calls"] - en.adapter_stats_before["totals"]["fused_calls"] == 63 * 24
            cells[f"{kernel}_{'graph' if graph else 'eager'}"] = {
                "ttft_ms": en.ttft_ms, "tpot_ms": en.runner_tpot_ms, "capture_setup_ms": en.capture_setup_ms,
                "replay_steps": en.replay_steps, "eos_replays": eos.replay_steps, "memory": memory_snapshot("cuda")}
            del runner
    capacity = inputs["eos"].shape[-1] + 1
    runner = GraniteStaticGraphRunner(model, capacity=capacity, use_cuda_graph=True)
    edge = runner.generate(inputs["eos"], max_new_tokens=2)
    assert edge.token_ids == expected["official"]["eos"][:2] and edge.replay_steps == 1
    assert int(runner.pos.item()) == capacity - 1 and int(runner.cache.get_seq_length()) == capacity
    with pytest.raises(CapacityError):
        runner.generate(inputs["eos"], max_new_tokens=3)
    with pytest.raises(CapacityError):
        runner._prepare(runner.ids, -1)
    assert int(runner.pos.item()) == capacity - 1
    record("full_model", {"status": "passed", "checkpoint": evidence, "input_ids": fixed,
                          "input_ids_sha256": hashlib.sha256(json.dumps(
                              fixed, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                          "fixture_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
                          "reference_token_ids": expected, "paths": cells, "capacity_passed": True,
                          "last_valid_cache_position": capacity - 1, "memory_end": memory_snapshot("cuda")})
