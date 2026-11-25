from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
FULL_SELECTION = TASK_ROOT / "config" / "full-selection.json"


def load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FullWorkflowTests(unittest.TestCase):
    def test_locked_full_selection_contract(self) -> None:
        selection = json.loads(FULL_SELECTION.read_text())
        windows = selection["windows"]
        self.assertEqual(selection["schema"], "task420-dsec-full-selection/1")
        self.assertEqual(selection["selected_count"], len(windows))
        self.assertEqual(len(windows), 1208)
        self.assertEqual(selection["source_sequence_count"], len(selection["raw_sequences"]))
        self.assertEqual(len(selection["raw_sequences"]), 52)
        self.assertEqual(selection["estimated_event_archive_bytes"], 83_671_979_840)
        self.assertEqual([window["sample_order"] for window in windows], list(range(1208)))
        self.assertEqual(len({window["candidate_id"] for window in windows}), 1208)
        self.assertTrue(all(window["qualified"] for window in windows))
        self.assertTrue(all(
            window["end_frame_exclusive"] - window["start_frame"] == 40
            for window in windows
        ))
        self.assertEqual(sum(window["split"] == "test" for window in windows), 203)
        self.assertEqual(sum(window["split"] == "train" for window in windows), 1005)
        self.assertEqual(
            hashlib.sha256(FULL_SELECTION.read_bytes()).hexdigest(),
            "ebf285ae65d77ad38ba75faaf3197dd0138f77307214de5ba3ba9e6d32ca66d5",
        )

    def test_pipeline_accepts_full_selection_size(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            selection_path = tmp_path / "selection.json"
            selection_path.write_bytes(FULL_SELECTION.read_bytes())
            selection = json.loads(selection_path.read_text())
            raw_root = tmp_path / "raw"
            raw_root.mkdir()
            raw_manifest = {
                "schema": "task420-dsec-raw-manifest/2",
                "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
                "selected_window_count": selection["selected_count"],
                "sequences": [
                    {"split": record["split"], "sequence": record["sequence"]}
                    for record in selection["raw_sequences"]
                ],
            }
            (raw_root / "raw_manifest.json").write_text(json.dumps(raw_manifest))
            program = "\n".join([
                "from pathlib import Path",
                "from src.pipeline import DSECPipeline",
                f"pipeline = DSECPipeline(selection_path=Path({str(selection_path)!r}), raw_root=Path({str(raw_root)!r}), cache_root=Path({str(tmp_path / 'cache')!r}), output_root=Path({str(tmp_path / 'output')!r}), expected_commit='0' * 40)",
                "assert len(pipeline.selected_windows()) == 1208",
                "assert len(pipeline.selected_windows(1208)) == 1208",
                "try:",
                "    pipeline.selected_windows(1209)",
                "except ValueError:",
                "    pass",
                "else:",
                "    raise AssertionError('selection bound must fail closed')",
            ])
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(TASK_ROOT)
            subprocess.run(
                [sys.executable, "-c", program],
                cwd=TASK_ROOT,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )

    def test_full_acquisition_plan_matches_locked_selection(self) -> None:
        load_script("census_pixels", TASK_ROOT / "scripts" / "census_pixels.py")
        acquire = load_script("task420_acquire_plan", TASK_ROOT / "scripts" / "acquire.py")
        selection_bytes = FULL_SELECTION.read_bytes()
        selection = json.loads(selection_bytes)
        plan = acquire.build_acquisition_plan(
            selection, hashlib.sha256(selection_bytes).hexdigest()
        )
        self.assertEqual(plan["source_sequence_count"], 52)
        self.assertEqual(plan["selected_window_count"], 1208)
        self.assertEqual(plan["selected_image_count"], 48_320)
        self.assertEqual(plan["event_archive_bytes"], 83_671_979_840)
        self.assertEqual(plan["complete_rgb_archive_bytes_not_downloaded"], 136_096_957_148)
        self.assertEqual(len(plan["records"]), 52)

    def test_full_audit_contract_binds_all_sample_ids(self) -> None:
        program = "\n".join([
            "import json, sys",
            "from pathlib import Path",
            f"sys.path.insert(0, {str(TASK_ROOT / 'scripts')!r})",
            "import audit",
            f"selection = json.loads(Path({str(FULL_SELECTION)!r}).read_text())",
            "contracts = audit.expected_sample_contracts(selection)",
            "assert len(contracts) == 1208",
            "assert contracts['Task_420_rgb_to_event_camera_motion_translation_000000000'][0] == 'test'",
            "assert contracts['Task_420_rgb_to_event_camera_motion_translation_000001207'][0] == 'train'",
        ])
        subprocess.run(
            [sys.executable, "-c", program],
            cwd=TASK_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

    def test_segmented_acquisition_does_not_create_shadow_copy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            census = load_script("census_pixels", TASK_ROOT / "scripts" / "census_pixels.py")
            acquire = load_script("task420_acquire", TASK_ROOT / "scripts" / "acquire.py")
            source = b"0123456789abcdef"
            acquire.CHUNK_SIZE = 4
            acquire.range_get = lambda _url, start, end, _counter: source[start:end + 1]
            destination = tmp_path / "events.zip"
            partial = tmp_path / "events.zip.partial"
            partial.write_bytes(source[:3])
            acquire.download_segmented("https://example.invalid/events.zip", destination, partial, len(source))
            self.assertEqual(destination.read_bytes(), source)
            self.assertFalse(partial.exists())
            self.assertFalse((tmp_path / "events.zip.segments").exists())
            self.assertIs(census.ByteCounter, acquire.ByteCounter)


if __name__ == "__main__":
    unittest.main()
