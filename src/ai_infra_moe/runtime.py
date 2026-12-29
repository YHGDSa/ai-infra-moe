"""Explicit process-local runtime setup. Importing this module performs no setup."""
from importlib.util import find_spec
import os
from pathlib import Path

from ai_infra_moe._compat import MissingOptionalDependencyError, require_torch


def configure_triton_env(*, cache_dir=None, cuda_path=None):
    """Set the cache path and, on Windows, locate a CUDA installation with ptxas."""
    spec = find_spec("triton")
    if spec is None:
        raise MissingOptionalDependencyError("triton", "cuda", "Triton environment setup")
    cache = Path(cache_dir or os.environ.get("TRITON_CACHE_DIR") or
                 Path.home() / ".cache" / "ai-infra-moe" / "triton").expanduser().resolve()
    toolchain = None
    if os.name == "nt":
        bundled = Path(spec.origin).parent / "backends" / "nvidia"
        choices = [cuda_path] if cuda_path is not None else [os.environ.get("CUDA_PATH"), bundled]
        for candidate in choices:
            if candidate and (Path(candidate).expanduser() / "bin" / "ptxas.exe").is_file():
                toolchain = Path(candidate).expanduser().resolve()
                break
        if toolchain is None:
            raise RuntimeError("Windows Triton needs bin/ptxas.exe. Specify a CUDA toolkit or use triton-windows.")
    os.environ["TRITON_CACHE_DIR"] = str(cache)
    if toolchain is not None:
        os.environ["CUDA_PATH"] = str(toolchain)
    return {"triton_cache_dir": str(cache), "cuda_path": str(toolchain) if toolchain else None}


def configure_deterministic_runtime(*, fill_uninitialized_memory=True):
    """Set the FP32 inference contract before CUDA initialization."""
    if type(fill_uninitialized_memory) is not bool:
        raise TypeError("fill_uninitialized_memory must be bool")
    torch = require_torch("deterministic runtime")
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if workspace not in (None, ":4096:8", ":16:8"):
        raise ValueError("deterministic cuBLAS requires :4096:8 or :16:8")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.utils.deterministic.fill_uninitialized_memory = fill_uninitialized_memory
