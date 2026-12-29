"""Fixed-prompt BF16 mixed-path trajectory verifier CLI boundary.

Legacy source: ``stage13/verify_trajectory.py``.
"""

from __future__ import annotations

from ai_infra_moe._compat import UnimplementedFeatureError


def run_verify_trajectory() -> None:
    """Report the package migration boundary for the historical BF16 verifier."""
    raise UnimplementedFeatureError("verify-trajectory")
