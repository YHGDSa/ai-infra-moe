"""Bounded local byte search over candidate files and zip archives (stdlib-only).

Migrated from ``stage15/trace_archives.py``. Never extracts zip members, never
follows symlinks/reparse points, and enforces explicit metadata/content budgets.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
from typing import Any
import zipfile

DEFAULT_BUDGET: dict[str, int] = {
    "metadata_entries": 100000,
    "source_entries": 50000,
    "candidates": 25000,
    "total_bytes": 128 * 1024 * 1024,
    "single_bytes": 1024 * 1024,
    "zip_members": 50000,
}

EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        ".hf-cache",
        ".models",
        ".venv",
        ".venv-qwen",
        ".triton-cache",
        ".pytest_cache",
        "__pycache__",
        "models",
        ".codex",
        ".agents",
        ".aws",
    }
)

DEFAULT_CANDIDATE_ROOTS: tuple[str, ...] = (
    "manifests",
    "github_upload",
    "supervisor_evidence",
)


def _read_bounded_stream(stream: Any, expected_bytes: int, single_limit: int) -> str:
    digest = hashlib.sha256()
    size = 0
    while True:
        block = stream.read(min(65536, single_limit - size + 1))
        if not block:
            break
        size += len(block)
        if size > expected_bytes or size > single_limit:
            raise ValueError("source_size_changed_or_over_budget")
        digest.update(block)
    if size != expected_bytes:
        raise ValueError("source_size_changed")
    return digest.hexdigest()


def scan_archives(
    root: Path,
    targets: set[str],
    budget: dict[str, int] | None = None,
    candidate_roots: tuple[str, ...] = DEFAULT_CANDIDATE_ROOTS,
) -> dict[str, Any]:
    """Perform a bounded read-only SHA-256 search across files and zip archives."""
    active_budget = dict(DEFAULT_BUDGET if budget is None else budget)
    result: dict[str, Any] = {
        "status": "running",
        "budget": active_budget,
        "target_sha256": sorted(targets),
        "candidate_roots": list(candidate_roots),
        "archives": [],
        "git_sources": [],
        "sources": [],
        "uncovered": [],
        "excluded_directories": [],
        "counts": {
            "metadata_entries": 0,
            "source_entries": 0,
            "candidates_read": 0,
            "bytes_read": 0,
        },
        "matches": [],
        "stop_reason": None,
        "gpu_executed": False,
    }

    def rel(path: Path) -> str:
        return path.relative_to(root).as_posix()

    def skip(source: str, reason: str) -> None:
        result["uncovered"].append({"source": source, "reason": reason})

    enumerated_files: list[dict[str, Any]] = []
    stack = [root]
    while stack:
        directory = stack.pop()
        if result["counts"]["metadata_entries"] >= active_budget["metadata_entries"]:
            for pending in [directory] + stack:
                skip(rel(pending), "metadata_budget_unenumerated_directory")
            result["stop_reason"] = "metadata_budget"
            break
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
        except OSError as exc:
            skip(rel(directory), f"enumeration_error:{type(exc).__name__}")
            result["stop_reason"] = "source_error"
            break
        for entry in entries:
            path = Path(entry.path)
            result["counts"]["metadata_entries"] += 1
            if result["counts"]["metadata_entries"] > active_budget["metadata_entries"]:
                skip(rel(directory), "metadata_budget_partial_directory")
                result["stop_reason"] = "metadata_budget"
                break
            try:
                attrs = entry.stat(follow_symlinks=False)
            except OSError as exc:
                skip(rel(path), f"stat_error:{type(exc).__name__}")
                result["stop_reason"] = "source_error"
                break
            if entry.is_symlink() or (getattr(attrs, "st_file_attributes", 0) & 0x400):
                skip(rel(path), "link_or_reparse_not_followed")
                continue
            if entry.is_dir(follow_symlinks=False):
                if entry.name == ".git":
                    result["git_sources"].append(rel(path))
                    skip(rel(path), "git_object_source_not_scanned_under_this_budget")
                elif entry.name in EXCLUDE_DIRS:
                    result["excluded_directories"].append(rel(path))
                else:
                    stack.append(path)
            elif entry.is_file(follow_symlinks=False):
                if entry.name == ".git":
                    result["git_sources"].append(rel(path))
                    skip(rel(path), "git_indirection_not_followed")
                if path.suffix.lower() == ".zip":
                    result["archives"].append(rel(path))
                enumerated_files.append(
                    {"kind": "file", "path": rel(path), "bytes": attrs.st_size}
                )
        if result["stop_reason"] is not None:
            break

    candidates = [
        item
        for item in enumerated_files
        if any(item["path"] == prefix or item["path"].startswith(prefix + "/") for prefix in candidate_roots)
    ]

    for archive_name in sorted(set(result["archives"])):
        try:
            with zipfile.ZipFile(root / archive_name) as archive:
                members = archive.infolist()
                if len(members) > active_budget["zip_members"]:
                    skip(archive_name, "zip_member_inventory_budget")
                    result["stop_reason"] = result["stop_reason"] or "zip_member_inventory_budget"
                    continue
                for index, member in enumerate(members):
                    if member.is_dir():
                        continue
                    if stat.S_ISLNK(member.external_attr >> 16):
                        skip(f"{archive_name}!{member.filename}", "archive_symlink")
                        continue
                    candidates.append(
                        {
                            "kind": "zip",
                            "path": archive_name,
                            "member": member.filename,
                            "index": index,
                            "bytes": member.file_size,
                        }
                    )
        except (OSError, zipfile.BadZipFile) as exc:
            skip(archive_name, f"archive_error:{type(exc).__name__}")
            result["stop_reason"] = "source_error"

    candidates.sort(key=lambda entry: (entry["path"], entry.get("index", -1)))

    for item in candidates:
        source = (
            f"{item['path']}!{item['member']}"
            if item["kind"] == "zip"
            else item["path"]
        )
        result["counts"]["source_entries"] += 1
        if result["counts"]["source_entries"] > active_budget["source_entries"]:
            skip(source, "source_inventory_budget")
            result["stop_reason"] = result["stop_reason"] or "source_inventory_budget"
            continue
        if result["stop_reason"] is not None:
            skip(source, f"not_read_after_stop:{result['stop_reason']}")
            continue
        if item["bytes"] > active_budget["single_bytes"]:
            skip(source, "single_member_budget")
            result["stop_reason"] = result["stop_reason"] or "single_member_budget"
            continue
        if (
            result["counts"]["candidates_read"] >= active_budget["candidates"]
            or result["counts"]["bytes_read"] + item["bytes"] > active_budget["total_bytes"]
        ):
            result["stop_reason"] = result["stop_reason"] or "total_content_budget"
            skip(source, "not_read_after_stop:total_content_budget")
            continue
        try:
            if item["kind"] == "file":
                with (root / item["path"]).open("rb") as stream:
                    sha = _read_bounded_stream(
                        stream, item["bytes"], active_budget["single_bytes"]
                    )
            else:
                with zipfile.ZipFile(root / item["path"]) as archive:
                    member = archive.infolist()[item["index"]]
                    with archive.open(member) as stream:
                        sha = _read_bounded_stream(
                            stream, item["bytes"], active_budget["single_bytes"]
                        )
            result["counts"]["candidates_read"] += 1
            result["counts"]["bytes_read"] += item["bytes"]
            record = {**item, "sha256": sha}
            result["sources"].append(record)
            if sha in targets:
                result["matches"].append(record)
        except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, NotImplementedError) as exc:
            skip(source, f"read_error:{type(exc).__name__}")
            result["stop_reason"] = "source_error"

    if result["git_sources"] and result["stop_reason"] is None:
        result["stop_reason"] = "git_sources_uncovered"
    result["status"] = (
        "bounded_scan_completed"
        if result["stop_reason"] is None
        else "bounded_scan_incomplete"
    )
    matched = {entry["sha256"] for entry in result["matches"]}
    result["unmatched_sha256"] = sorted(set(targets) - matched)
    result["conclusion"] = (
        "Exact byte search in declared readable candidates only; "
        "no global absence claim, no reconstruction"
    )
    return result
