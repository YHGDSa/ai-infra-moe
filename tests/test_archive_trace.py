"""Synthetic bounded archive-trace tests migrated from stage15/test_trace_archives.py."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile

from ai_infra_moe.evidence.archive_trace import DEFAULT_BUDGET, scan_archives


class ArchiveTraceTests(unittest.TestCase):
    def test_renamed_and_archive_match_without_extracting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "supervisor_evidence").mkdir()
            data = b"old version\r\n"
            (root / "supervisor_evidence/renamed.bak").write_bytes(data)
            with zipfile.ZipFile(root / "stored.zip", "w") as zf:
                zf.writestr("flat/another.old", data)
            before = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            result = scan_archives(root, {hashlib.sha256(data).hexdigest()})
            self.assertEqual(len(result["matches"]), 2)
            self.assertEqual(result["unmatched_sha256"], [])
            self.assertEqual(
                before,
                {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()},
            )

    def test_missing_target_is_scoped_negative(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = scan_archives(Path(tmp), {"0" * 64})
            self.assertEqual(result["status"], "bounded_scan_completed")
            self.assertEqual(result["matches"], [])
            self.assertEqual(result["unmatched_sha256"], ["0" * 64])

    def test_single_size_limit_lists_uncovered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "github_upload").mkdir()
            (root / "github_upload/x").write_bytes(b"abcd")
            result = scan_archives(root, set(), {**DEFAULT_BUDGET, "single_bytes": 3})
            self.assertEqual(result["counts"]["bytes_read"], 0)
            self.assertEqual(result["uncovered"][0]["reason"], "single_member_budget")

    def test_total_budget_is_explicit_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "github_upload").mkdir()
            (root / "github_upload/x").write_bytes(b"abcd")
            result = scan_archives(root, set(), {**DEFAULT_BUDGET, "total_bytes": 3})
            self.assertEqual(result["stop_reason"], "total_content_budget")
            self.assertEqual(result["counts"]["bytes_read"], 0)
            self.assertEqual(result["status"], "bounded_scan_incomplete")
