"""Load the locally verified Granite checkpoint without a network fallback."""
import json
from pathlib import Path

from ai_infra_moe._compat import require_torch, require_transformers
from ai_infra_moe.adapters.granite import install
from ai_infra_moe.evidence.verify import sha256_file
from ai_infra_moe.runners.granite_static_graph import memory_snapshot
from ai_infra_moe.runtime import configure_deterministic_runtime, configure_triton_env

REPO = "ibm-granite/granite-3.1-1b-a400m-instruct"
REVISION = "0da7a48b0276d500ce5922fd2b33944091fc6c09"
FILES = frozenset(("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                   "special_tokens_map.json", "added_tokens.json", "merges.txt", "vocab.json", "model.safetensors"))


class InsufficientVRAMError(RuntimeError):
    def __init__(self, snapshot, required_bytes):
        self.snapshot = snapshot
        self.required_bytes = required_bytes
        super().__init__(f"FP32 load needs {required_bytes} free bytes; CUDA reports {snapshot['free_bytes']}")


def verify_checkpoint(model_dir):
    folder = Path(model_dir).resolve(strict=True)
    manifest_path = folder / "verified_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["repo"] != REPO or manifest["revision"] != REVISION:
        raise ValueError("checkpoint identity does not match the pinned Granite model")
    entries = {entry["name"]: entry for entry in manifest["files"]}
    if set(entries) != FILES or len(manifest["files"]) != len(FILES):
        raise ValueError("invalid checkpoint manifest file set")
    if any(path.name not in FILES | {"verified_manifest.json"} for path in folder.iterdir()):
        raise ValueError("checkpoint directory has files outside the verified manifest")
    for name, entry in entries.items():
        path = folder / name
        if (not path.is_file() or path.resolve().parent != folder or path.stat().st_size != entry["size"]
                or sha256_file(path) != entry["sha256"]):
            raise ValueError(f"checkpoint verification failed: {name}")
    return folder, entries["model.safetensors"]["size"], sha256_file(manifest_path)


def _prepare_mixed_cpu(model, torch):
    expert_suffixes = (".block_sparse_moe.input_linear.weight", ".block_sparse_moe.output_linear.weight")
    parameters = list(model.named_parameters())
    experts = [parameter for name, parameter in parameters if name.endswith(expert_suffixes)]
    if len(experts) != 48 or any(p.dtype != torch.bfloat16 for p in experts):
        raise ValueError("expected 48 native BF16 expert tensors in the pinned checkpoint")
    if any(p.device.type != "cpu" for _, p in parameters):
        raise ValueError("mixed storage must be prepared before CUDA transfer")
    for name, parameter in parameters:
        if not name.endswith(expert_suffixes):
            parameter.data = parameter.detach().float()
    return sum(p.numel() * p.element_size() for p in model.parameters())


def load_fp32(model_dir, *, decode_kernel="triton", fill=True, cache_dir=None,
              expert_weight_dtype="fp32"):
    if expert_weight_dtype not in ("fp32", "bf16"):
        raise ValueError("expert_weight_dtype must be fp32 or bf16")
    torch = require_torch("FP32 Granite loading")
    hf = require_transformers("FP32 Granite loading")
    if hf.__version__ != "4.51.3":
        raise RuntimeError("FP32 Granite requires transformers==4.51.3")
    configure_triton_env(cache_dir=cache_dir)
    configure_deterministic_runtime(fill_uninitialized_memory=fill)
    folder, checkpoint_bytes, manifest_sha256 = verify_checkpoint(model_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("FP32 Granite execution requires CUDA")
    before = memory_snapshot("cuda")
    minimum = checkpoint_bytes * 2 + 512 * 1024**2
    if expert_weight_dtype == "fp32" and before["free_bytes"] < minimum:
        raise InsufficientVRAMError(before, minimum)
    tokenizer = hf.AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    mixed = expert_weight_dtype == "bf16"
    model = hf.AutoModelForCausalLM.from_pretrained(
        folder, torch_dtype=torch.bfloat16 if mixed else torch.float32,
        attn_implementation="sdpa", use_safetensors=True,
        low_cpu_mem_usage=False, local_files_only=True, trust_remote_code=False,
    ).eval().requires_grad_(False)
    if mixed:
        minimum = _prepare_mixed_cpu(model, torch) + 512 * 1024**2
        pre_transfer = memory_snapshot("cuda")
        if pre_transfer["free_bytes"] < minimum:
            raise InsufficientVRAMError(pre_transfer, minimum)
    model.to("cuda")
    pointers = {id(p): p.data_ptr() for p in model.parameters()}
    wrappers = install(model, "triton", decode_kernel=decode_kernel, expert_weight_dtype=expert_weight_dtype)
    if pointers != {id(p): p.data_ptr() for p in model.parameters()}:
        raise RuntimeError("Granite adapter changed checkpoint parameter identity")
    return model, tokenizer, wrappers, {"repo": REPO, "revision": REVISION,
                                        "manifest_sha256": manifest_sha256, "before": before,
                                        "expert_weight_dtype": expert_weight_dtype, "required_free_bytes": minimum,
                                        "after": memory_snapshot("cuda")}
