"""The Full receipt must survive a create-only resume and bind its audit."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, TASK_ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GENERATOR = load_script("generate_full")
AUDITOR = load_script("audit_full")


class FullResumeTests(unittest.TestCase):
    def test_default_identity_resolves_inside_exported_checkout(self) -> None:
        import subprocess
        resolved = subprocess.check_output(
            ["git", "-C", str(GENERATOR.REPOSITORY_ROOT), "rev-parse", "--show-toplevel"],
            text=True,
        ).strip()
        expected = subprocess.check_output(
            ["git", "-C", str(TASK_ROOT), "rev-parse", "--show-toplevel"],
            text=True,
        ).strip()
        self.assertEqual(resolved, expected)

    def test_manifest_is_stable_and_audit_rejects_identity_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            arguments = {
                "run_id": "a" * 64,
                "producing_commit": "b" * 40,
                "source_census": {"census_digest": "c" * 64},
                "depth_census": {"depth_census_digest": "d" * 64},
                "raw_manifest": {"manifest_digest": "e" * 64},
                "candidate_count": 2,
                "output": output,
            }
            first = GENERATOR.generation_manifest(**arguments)
            second = GENERATOR.generation_manifest(**arguments)
            self.assertEqual(first, second)
            path = output / "_FULL_GENERATION_RUN.json"
            path.write_text(json.dumps(first), encoding="utf-8")
            verified = AUDITOR.verify_generation_manifest(
                output, run_id="a" * 64, commit="b" * 40, sample_count=2
            )
            self.assertEqual(verified["manifest_digest"], first["manifest_digest"])
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                AUDITOR.verify_generation_manifest(
                    output, run_id="f" * 64, commit="b" * 40, sample_count=2
                )
            first["candidate_count"] = 3
            path.write_text(json.dumps(first), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                AUDITOR.verify_generation_manifest(
                    output, run_id="a" * 64, commit="b" * 40, sample_count=2
                )


if __name__ == "__main__":
    unittest.main()
