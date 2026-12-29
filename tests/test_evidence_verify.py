"""Synthetic evidence-verification tests migrated from stage14/test_verify_evidence.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ai_infra_moe.evidence.verify import InvalidEvidence, sha256_file, verify_evidence


class EvidenceVerificationTests(unittest.TestCase):
    def _fixture(self, root: Path) -> dict[str, object]:
        (root / "r.json").write_text('{"status":"passed","count":54}', encoding="utf-8")
        (root / "m.json").write_text(
            json.dumps({"files": [{"path": "r.json", "sha256": sha256_file(root / "r.json")}]}),
            encoding="utf-8",
        )
        return {
            "scope": "synthetic only",
            "pinned_files": [{"path": "m.json", "sha256": sha256_file(root / "m.json")}],
            "manifests": [{"path": "m.json", "entries_field": "files"}],
            "claims": [
                {"id": "status", "path": "r.json", "keys": ["status"], "expected": "passed"},
                {"id": "count", "path": "r.json", "keys": ["count"], "expected": 54},
            ],
            "protected_files": [],
            "archives": [],
            "ledger_files": ["m.json"],
        }

    def test_valid_deterministic_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = self._fixture(root)
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            first, code1 = verify_evidence(root, spec)
            second, code2 = verify_evidence(root, spec)
            self.assertEqual((code1, code2), (0, 0))
            self.assertEqual(first, second)
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})

    def test_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = self._fixture(root)
            (root / "r.json").unlink()
            with self.assertRaisesRegex(InvalidEvidence, "missing"):
                verify_evidence(root, spec)

    def test_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = self._fixture(root)
            spec["pinned_files"] = [{"path": "../outside.json", "sha256": "0" * 64}]
            with self.assertRaisesRegex(InvalidEvidence, "outside declared root"):
                verify_evidence(root, spec)

    def test_hash_mismatch_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = self._fixture(root)
            (root / "r.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(InvalidEvidence, "hash mismatch"):
                verify_evidence(root, spec)

    def test_semantic_and_type_mismatch(self) -> None:
        for index in (0, 1):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                spec = self._fixture(root)
                claims = spec["claims"]
                assert isinstance(claims, list)
                claims[index]["expected"] = "wrong" if index == 0 else True
                with self.assertRaisesRegex(InvalidEvidence, "semantic mismatch"):
                    verify_evidence(root, spec)

    def test_archive_mismatch_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = self._fixture(root)
            (root / "archive.json").write_text(
                json.dumps({"files": [{"path": "r.json", "sha256": "0" * 64}]}),
                encoding="utf-8",
            )
            spec["archives"] = [{"path": "archive.json", "entries_field": "files"}]
            result, code = verify_evidence(root, spec)
            self.assertEqual(code, 1)
            self.assertEqual(result["status"], "blocked_archive_references")
            self.assertEqual(len(result["archive_conflicts"]), 1)

    def test_dag_missing_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = self._fixture(root)
            manifest = json.loads((root / "m.json").read_text(encoding="utf-8"))
            manifest["previous_manifest"] = "lost.json"
            (root / "m.json").write_text(json.dumps(manifest), encoding="utf-8")
            spec["pinned_files"] = [{"path": "m.json", "sha256": sha256_file(root / "m.json")}]
            spec["manifests"] = [
                {
                    "path": "m.json",
                    "entries_field": "files",
                    "edges": [{"field": "previous_manifest", "target": "lost.json"}],
                }
            ]
            with self.assertRaisesRegex(InvalidEvidence, "missing"):
                verify_evidence(root, spec)

    def test_cli_failure_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = self._fixture(root)
            claims = spec["claims"]
            assert isinstance(claims, list)
            claims[0]["expected"] = "wrong"
            (root / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
            env_src = str(Path(__file__).resolve().parents[1] / "src")
            run = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "ai_infra_moe.cli.main",
                    "verify-evidence",
                    "--root",
                    str(root),
                    "--spec",
                    "spec.json",
                ],
                cwd=tmp,
                env={"PYTHONPATH": env_src},
                capture_output=True,
                text=True,
            )
            self.assertEqual(run.returncode, 1)
            self.assertEqual(json.loads(run.stdout)["status"], "invalid_evidence")
