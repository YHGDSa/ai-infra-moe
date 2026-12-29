"""Standard Python package for AI_infra_MOE operators, adapters, CLI, and evidence tools."""

from ai_infra_moe._compat import (
    MissingOptionalDependencyError,
    UnimplementedFeatureError,
    dependency_status,
    has_torch,
    has_transformers,
    has_triton,
)
from ai_infra_moe.core.candidate import CandidateInputSpec, select_candidate_backend
from ai_infra_moe.core.config import MoEConfig
from ai_infra_moe.core.contracts import (
    DEFAULT_LOGIT_TOLERANCE,
    LogitTolerance,
    RuntimeNumericContract,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "CandidateInputSpec",
    "DEFAULT_LOGIT_TOLERANCE",
    "LogitTolerance",
    "MissingOptionalDependencyError",
    "MoEConfig",
    "RuntimeNumericContract",
    "UnimplementedFeatureError",
    "dependency_status",
    "has_torch",
    "has_transformers",
    "has_triton",
    "select_candidate_backend",
]
