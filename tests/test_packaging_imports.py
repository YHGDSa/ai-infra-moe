"""Verify clean src-layout importability and absence of sys.path hacks."""

from __future__ import annotations

import importlib
from pathlib import Path
import pytest

from ai_infra_moe._compat import MissingOptionalDependencyError, has_torch, has_transformers, has_triton

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "ai_infra_moe"

ALL_MODULES = [".".join(p.with_suffix("").relative_to(SRC_ROOT.parent).parts).removesuffix(".__init__")
               for p in sorted(SRC_ROOT.rglob("*.py"))]


def test_no_sys_path_mutation_in_package_source() -> None:
    offenders: list[str] = []
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        if "sys.path" in text:
            offenders.append(py_file.relative_to(SRC_ROOT).as_posix())
    assert offenders == [], f"Unexpected sys.path reference in: {offenders}"


@pytest.mark.parametrize("module_name", ALL_MODULES)
def test_all_modules_importable_without_gpu(module_name: str) -> None:
    mod = importlib.import_module(module_name)
    assert mod.__name__ == module_name


def test_optional_dependency_guards() -> None:
    from ai_infra_moe.core.routing import topk_router
    from ai_infra_moe.core.config import MoEConfig
    from ai_infra_moe.core.triton_grouped import segment_matmul
    from ai_infra_moe.cli.verify_trajectory import run_verify_trajectory
    from ai_infra_moe._compat import UnimplementedFeatureError

    cfg = MoEConfig()
    if not has_torch():
        with pytest.raises(MissingOptionalDependencyError, match="torch"):
            topk_router(None, None, cfg)
    if not (has_torch() and has_triton()):
        with pytest.raises(MissingOptionalDependencyError):
            segment_matmul(None, None, None)
    with pytest.raises(UnimplementedFeatureError):
        run_verify_trajectory()
