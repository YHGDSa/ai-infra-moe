"""Optional dependency detection and lazy-import guards.

Allows pure-CPU metadata, config, contracts, CLI, and evidence verification
modules to import cleanly without requiring torch, triton, or transformers.
"""

from __future__ import annotations

import importlib
import importlib.util
from types import ModuleType


class UnimplementedFeatureError(RuntimeError):
    """Raised by a declared feature whose execution has yet to migrate."""

    def __init__(self, feature: str) -> None:
        super().__init__(f"{feature} is not implemented in this package release.")


class MissingOptionalDependencyError(ImportError):
    """Raised when an optional runtime dependency (torch/triton/transformers) is needed."""

    def __init__(self, package: str, extra: str, feature: str) -> None:
        self.package = package
        self.extra = extra
        self.feature = feature
        super().__init__(
            f"{feature} requires optional package {package!r}. "
            f"Install with `pip install ai-infra-moe[{extra}]`."
        )


def _is_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def has_torch() -> bool:
    """Return True if PyTorch is importable in the current environment."""
    return _is_available("torch")


def has_triton() -> bool:
    """Return True if Triton is importable in the current environment."""
    return _is_available("triton")


def has_transformers() -> bool:
    """Return True if HuggingFace transformers is importable."""
    return _is_available("transformers")


def require_torch(feature: str = "Tensor MoE execution") -> ModuleType:
    """Import and return ``torch`` or raise ``MissingOptionalDependencyError``."""
    if not has_torch():
        raise MissingOptionalDependencyError("torch", "torch", feature)
    return importlib.import_module("torch")


def require_triton(feature: str = "Triton CUDA MoE kernels") -> ModuleType:
    """Import and return ``triton`` or raise ``MissingOptionalDependencyError``."""
    if not has_triton():
        raise MissingOptionalDependencyError("triton", "cuda", feature)
    return importlib.import_module("triton")


def require_transformers(feature: str = "HuggingFace model loading") -> ModuleType:
    """Import and return ``transformers`` or raise ``MissingOptionalDependencyError``."""
    if not has_transformers():
        raise MissingOptionalDependencyError("transformers", "hf", feature)
    return importlib.import_module("transformers")


def dependency_status() -> dict[str, bool]:
    """Return availability status for all optional runtime dependencies."""
    return {
        "torch": has_torch(),
        "triton": has_triton(),
        "transformers": has_transformers(),
    }
