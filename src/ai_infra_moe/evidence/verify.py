"""Read-only, stdlib-only evidence verification.

Migrated from ``stage14/verify_evidence.py``. Preserves strict path containment,
SHA-256 integrity checks, manifest DAG edge checks, strict-type semantic claim
checks, and non-zero exit reporting for archive conflicts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class InvalidEvidence(Exception):
    """Raised when declared evidence files, manifests, or claims fail verification."""


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of ``path`` in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_evidence(root: Path, spec: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Verify pinned files, manifests, semantic claims, protected files, and archives.

    Returns:
        ``(report_dict, exit_code)`` where ``exit_code`` is ``1`` if archive
        reference conflicts exist and ``0`` when all declared evidence passes.
    """
    resolved_root = root.resolve()
    checked: dict[str, str] = {}

    def resolve_member(name: str) -> Path:
        target = (resolved_root / name).resolve()
        if not target.is_relative_to(resolved_root):
            raise InvalidEvidence(f"path outside declared root: {name}")
        if not target.is_file():
            raise InvalidEvidence(f"missing: {name}")
        return target

    def check_hash(name: str, expected: str) -> None:
        actual = checked.setdefault(name, sha256_file(resolve_member(name)))
        if actual != expected:
            raise InvalidEvidence(f"hash mismatch: {name}")

    def load_json(name: str) -> dict[str, Any]:
        return json.loads(resolve_member(name).read_text(encoding="utf-8"))

    for entry in spec["pinned_files"]:
        check_hash(entry["path"], entry["sha256"])

    manifest_ref_count = 0
    for node in spec["manifests"]:
        manifest = load_json(node["path"])
        entries = manifest.get(node["entries_field"])
        if not isinstance(entries, list):
            raise InvalidEvidence(f"manifest schema: {node['path']}")
        manifest_ref_count += len(entries)
        for entry in entries:
            check_hash(entry["path"], entry["sha256"])
        for edge in node.get("edges", []):
            value = manifest[edge["field"]]
            target = value["path"] if isinstance(value, dict) else value
            if target != edge["target"]:
                raise InvalidEvidence(f"manifest edge changed: {node['path']}")
            resolve_member(target)

    for claim in spec["claims"]:
        value: Any = load_json(claim["path"])
        try:
            for key in claim["keys"]:
                value = value[key]
        except (KeyError, IndexError, TypeError) as exc:
            raise InvalidEvidence(f"claim path missing: {claim['id']}") from exc
        if type(value) is not type(claim["expected"]) or value != claim["expected"]:
            raise InvalidEvidence(f"semantic mismatch: {claim['id']}")

    for entry in spec["protected_files"]:
        check_hash(entry["path"], entry["sha256"])

    conflicts: list[dict[str, str]] = []
    for node in spec["archives"]:
        manifest = load_json(node["path"])
        for entry in manifest[node["entries_field"]]:
            actual = sha256_file(resolve_member(entry["path"]))
            if actual != entry["sha256"]:
                conflicts.append(
                    {
                        "manifest": node["path"],
                        "path": entry["path"],
                        "expected": entry["sha256"],
                        "actual": actual,
                    }
                )

    ledger = {name: sha256_file(resolve_member(name)) for name in spec["ledger_files"]}
    seal = spec.get("seal_manifest")
    if seal is not None:
        for entry in load_json(seal)["files"]:
            if entry["path"] in spec["ledger_files"]:
                check_hash(entry["path"], entry["sha256"])

    ledger_digest = hashlib.sha256(
        json.dumps(ledger, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    status = "blocked_archive_references" if conflicts else "declared_evidence_verified"
    report = {
        "status": status,
        "current_manifest_count": len(spec["manifests"]),
        "current_references": manifest_ref_count,
        "pinned_files_checked": len(spec["pinned_files"]),
        "claims_checked": len(spec["claims"]),
        "archive_conflicts": conflicts,
        "ledger_sha256": ledger_digest,
        "ledger_files": ledger,
        "scope": spec["scope"],
        "gpu_executed": False,
    }
    return report, (1 if conflicts else 0)
