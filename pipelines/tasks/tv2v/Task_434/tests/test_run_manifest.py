from __future__ import annotations

import copy
import json
import importlib.util
import io
import tempfile
import unittest
import subprocess
import venv
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from core import compute_sample_fingerprint
from src.pipeline.config import PIPELINE_NAME, PIPELINE_VERSION, TASK
from src.pipeline.run_manifest import (
    PREPUBLICATION_SCHEMA,
    PrepublicationError,
    canonical_generation_invocation,
    inventory_output_packet,
    seal_gate_b_prepublication,
    verify_prepublication_publication,
)


COMMIT = "a" * 40
SELECTION_SHA256 = "b" * 64
MANIFEST_SHA256 = "c" * 64
RENDER_SHA256 = "d" * 64
RAW_INVENTORY_SHA256 = "e" * 64
RECEIPT_SHA256 = "f" * 64


def _selection() -> dict:
    entries = [
        {
            "order": index,
            "ordinal": 100 + index,
            "sample_id": (
                "Task_434_dual_ir_satellite_to_radar_video_translation_"
                f"{100 + index:09d}"
            ),
            "event_id": f"Sfixture{index}",
            "spatial_id": f"footprint{index}",
            "split": "train",
            "source_times_utc": {
                modality: "2018-01-01T00:00:00Z"
                for modality in ("ir069", "ir107", "vil")
            },
        }
        for index in range(8)
    ]
    return {
        "sample_count": 8,
        "selected_ordinals": [entry["ordinal"] for entry in entries],
        "entries": entries,
    }


def _generation_result(selection: dict, packet: Path) -> dict:
    from src.pipeline.selection import selection_entry_sha256

    inventory = inventory_output_packet(
        packet,
        selection=selection,
        selection_sha256=SELECTION_SHA256,
        expected_commit=COMMIT,
    )
    return {
        "candidate_count": 8,
        "written": 0,
        "skipped": 8,
        "failed": 0,
        "source_preflight": {
            "candidate_count": 10_437,
            "source_object_count": 30,
            "verified_binding_count": 31_311,
            "verified_tensor_count": 31_311,
        },
        "sample_ids": sorted(entry["sample_id"] for entry in selection["entries"]),
        "manifest_sha256": MANIFEST_SHA256,
        "render_contract_sha256": RENDER_SHA256,
        "raw_inventory_sha256": RAW_INVENTORY_SHA256,
        "acquisition_receipt_sha256": RECEIPT_SHA256,
        "gate_b_selection_sha256": SELECTION_SHA256,
        "gate_b_selection_entry_sha256": {
            entry["sample_id"]: selection_entry_sha256(entry)
            for entry in selection["entries"]
        },
        "output_inventory": inventory["inventory"],
        "output_inventory_sha256": inventory["inventory_sha256"],
    }


def _metadata(sample_id: str, selection: dict) -> dict:
    entry = next(item for item in selection["entries"] if item["sample_id"] == sample_id)
    raw_uri = (
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
        "Task_434_dual_ir_satellite_to_radar_video_translation_data-pipeline/"
        "data/vil/2018/SEVIR_VIL_TEST_2018_0101.h5?versionId=fixture-version"
    )
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": dict(TASK),
        "source": {
            "dataset": "SEVIR",
            "split": "train",
            "sample_id": f"{entry['event_id']}:{entry['spatial_id']}",
            "uri": raw_uri,
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": 768,
                "height": 384,
                "fps": 2.0,
                "num_frames": 49,
            },
            "target": {
                "file": "target_video.mp4",
                "width": 768,
                "height": 768,
                "fps": 2.0,
                "num_frames": 49,
            },
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": COMMIT,
        },
        "optional": {
            "sevir_event_id": entry["event_id"],
            "sevir_spatial_id": entry["spatial_id"],
            "modalities": {
                modality: {"time_utc": value}
                for modality, value in entry["source_times_utc"].items()
            },
        },
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _write_packet(root: Path, selection: dict) -> None:
    for entry in selection["entries"]:
        sample = root / entry["sample_id"]
        sample.mkdir(parents=True)
        (sample / "input_video.mp4").write_bytes(b"input-mp4")
        (sample / "target_video.mp4").write_bytes(b"target-mp4")
        (sample / "prompt.txt").write_text("fixture prompt\n", encoding="utf-8")
        (sample / "metadata.json").write_text(
            json.dumps(_metadata(entry["sample_id"], selection), indent=2) + "\n",
            encoding="utf-8",
        )


class PrepublicationRunTests(unittest.TestCase):
    def test_packet_rejects_wrong_selected_source_with_valid_fingerprint(self) -> None:
        selection = _selection()
        with tempfile.TemporaryDirectory() as directory:
            packet = Path(directory) / "packet"
            _write_packet(packet, selection)
            sample_id = selection["entries"][0]["sample_id"]
            path = packet / sample_id / "metadata.json"
            original = json.loads(path.read_bytes())
            for field in ("event", "footprint", "split", "time", "source_id", "selection"):
                changed = copy.deepcopy(original)
                if field == "event":
                    changed["optional"]["sevir_event_id"] = "another-event"
                elif field == "footprint":
                    changed["optional"]["sevir_spatial_id"] = "another-footprint"
                elif field == "split":
                    changed["source"]["split"] = "test"
                elif field == "time":
                    changed["optional"]["modalities"]["vil"]["time_utc"] = "different-time"
                elif field == "source_id":
                    changed["source"]["sample_id"] = "another:source"
                else:
                    changed["optional"]["gate_b_selection"] = {"selection_sha256": SELECTION_SHA256}
                changed["identity"]["sample_fingerprint"] = compute_sample_fingerprint(changed)
                path.write_text(json.dumps(changed, indent=2) + "\n", encoding="utf-8")
                with self.subTest(field=field), self.assertRaises(PrepublicationError):
                    inventory_output_packet(
                        packet, selection=selection,
                        selection_sha256=SELECTION_SHA256, expected_commit=COMMIT,
                    )
            path.write_text(json.dumps(original, indent=2) + "\n", encoding="utf-8")
            observed = inventory_output_packet(
                packet, selection=selection,
                selection_sha256=SELECTION_SHA256, expected_commit=COMMIT,
            )
            self.assertEqual(observed["sample_count"], 8)

    def test_seal_cli_uses_venv_entrypoint_for_second_pass(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "seal_generation_run.py"
        spec = importlib.util.spec_from_file_location("task434_seal_venv_command", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = SimpleNamespace(
            manifest=Path("manifest.jsonl"), audit_output=Path("audit.json"),
            dataset_root=Path("data"), raw_inventory=Path("raw.json"),
            output_root=Path("packet"), selection=Path("selection.json"),
            selection_sha256=SELECTION_SHA256, output=Path("prepublication.json"),
        )
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "venv-python"
            executable.symlink_to(module.sys.executable)
            with (
                mock.patch.object(module, "parse_args", return_value=args),
                mock.patch.object(module.sys, "executable", str(executable)),
                mock.patch.object(module, "resolve_clean_commit", return_value=COMMIT),
                mock.patch.object(module, "compute_code_identity", return_value={}),
                mock.patch.object(module, "capture_runtime_environment", return_value={}),
                mock.patch.object(module, "seal_gate_b_prepublication", return_value={}) as seal,
                mock.patch.object(module.subprocess, "run", return_value=SimpleNamespace(stdout="{}")) as run,
                mock.patch.object(module.sys, "stdout", io.StringIO()),
            ):
                self.assertEqual(module.main(), 0)
            self.assertEqual(run.call_args.args[0][0], str(executable))
            self.assertEqual(seal.call_args.kwargs["invocation"]["python_executable"], str(executable))

    def test_seal_preserves_real_venv_entrypoint_and_environment(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "seal_generation_run.py"
        spec = importlib.util.spec_from_file_location("task434_seal_venv_regression", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "isolated-venv"
            venv.EnvBuilder(with_pip=False, symlinks=True).create(root)
            executable = root / "bin" / "python"
            self.assertTrue(executable.is_symlink())
            with mock.patch.object(module.sys, "executable", str(executable)):
                observed = module.active_python_executable()
            self.assertEqual(observed, str(executable))
            self.assertNotEqual(observed, str(executable.resolve()))
            child_prefix = subprocess.check_output(
                [observed, "-c", "import sys; print(sys.prefix)"], text=True
            ).strip()
            self.assertEqual(child_prefix, str(root))

    def test_seal_rejects_missing_active_python(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "seal_generation_run.py"
        spec = importlib.util.spec_from_file_location("task434_seal_missing_python", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with mock.patch.object(module.sys, "executable", ""), self.assertRaisesRegex(
            PrepublicationError, "interpreter path is missing"
        ):
            module.active_python_executable()

    def test_seal_cli_rechecks_clean_commit_after_second_pass(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "seal_generation_run.py"
        spec = importlib.util.spec_from_file_location("task434_seal_cli_regression", script)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = SimpleNamespace(
            manifest=Path("manifest.jsonl"),
            audit_output=Path("audit.json"),
            dataset_root=Path("data"),
            raw_inventory=Path("raw.json"),
            output_root=Path("packet"),
            selection=Path("selection.json"),
            selection_sha256=SELECTION_SHA256,
            output=Path("prepublication.json"),
        )
        invocation = {
            "python_executable": "python3.10",
            "entrypoint": "scripts/generate.py",
            "arguments": [],
        }
        with mock.patch.object(module, "parse_args", return_value=args), mock.patch.object(
            module, "FROZEN_RAW_ACQUISITION_RECEIPT_SHA256", RECEIPT_SHA256
        ), mock.patch.object(
            module, "FROZEN_RAW_INVENTORY_SHA256", RAW_INVENTORY_SHA256
        ), mock.patch.object(
            module, "resolve_clean_commit", side_effect=[COMMIT, "9" * 40]
        ), mock.patch.object(
            module, "canonical_generation_invocation", return_value=invocation
        ), mock.patch.object(
            module.subprocess,
            "run",
            return_value=SimpleNamespace(stdout="{}"),
        ), self.assertRaisesRegex(SystemExit, "HEAD changed"):
            module.main()

    def test_exact_packet_is_create_only_sealed_and_idempotent(self) -> None:
        selection = _selection()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            durable = root / "durable"
            _write_packet(packet, selection)
            selection_path = durable / "selection.json"
            manifest_path = durable / "manifest.jsonl"
            audit_path = durable / "manifest.audit.json"
            raw_inventory = durable / "raw-inventory.json"
            dataset_root = root / "raw" / "data"
            durable.mkdir()
            dataset_root.mkdir(parents=True)
            invocation = canonical_generation_invocation(
                manifest_path=manifest_path,
                audit_path=audit_path,
                dataset_root=dataset_root,
                raw_inventory_path=raw_inventory,
                output_root=packet,
                selection_path=selection_path,
                selection_sha256=SELECTION_SHA256,
            )
            code_identity = {
                "code_commit": COMMIT,
                "task_root": "pipelines/not_ready/Task_434_fixture",
                "task_tree_sha256": "1" * 64,
                "dependency_lock_path": (
                    "pipelines/not_ready/Task_434_fixture/requirements.txt"
                ),
                "dependency_lock_sha256": "2" * 64,
            }
            environment = {
                "python": "CPython 3.10.0",
                "locked_python_dependencies": {
                    "boto3": "1.42.97",
                    "h5py": "3.11.0",
                    "numpy": "2.0.2",
                },
                "ffmpeg": "ffmpeg fixture",
                "ffprobe": "ffprobe fixture",
            }
            output = durable / "gate-b-prepublication.json"
            precommit_check = mock.Mock()
            with mock.patch(
                "src.pipeline.run_manifest.verify_selection_publication",
                return_value=selection,
            ):
                first = seal_gate_b_prepublication(
                    output,
                    output_root=packet,
                    selection_path=selection_path,
                    expected_selection_sha256=SELECTION_SHA256,
                    generation_result=_generation_result(selection, packet),
                    code_identity=code_identity,
                    environment=environment,
                    invocation=invocation,
                    sealed_at_utc="2026-09-05T00:00:00Z",
                    precommit_check=precommit_check,
                )
                second = seal_gate_b_prepublication(
                    output,
                    output_root=packet,
                    selection_path=selection_path,
                    expected_selection_sha256=SELECTION_SHA256,
                    generation_result=_generation_result(selection, packet),
                    code_identity=code_identity,
                    environment=environment,
                    invocation=invocation,
                )
                verified = verify_prepublication_publication(
                    output,
                    expected_commit=COMMIT,
                    expected_selection_sha256=SELECTION_SHA256,
                    verify_local_outputs=True,
                )
            self.assertEqual(first, second)
            precommit_check.assert_called_once_with()
            self.assertEqual(verified["schema_version"], PREPUBLICATION_SCHEMA)
            self.assertEqual(verified["outputs"]["sample_count"], 8)
            self.assertEqual(verified["outputs"]["payload_object_count"], 32)
            self.assertEqual(
                verified["s3_publication"]["status"],
                "NOT_AUTHORIZED_NOT_ATTEMPTED",
            )
            self.assertNotEqual(verified["schema_version"], "tv2v-generation-run-manifest/1")

            (packet / selection["entries"][0]["sample_id"] / "prompt.txt").write_bytes(
                b"changed"
            )
            with mock.patch(
                "src.pipeline.run_manifest.verify_selection_publication",
                return_value=selection,
            ), self.assertRaisesRegex(PrepublicationError, "changed after sealing"):
                verify_prepublication_publication(output, verify_local_outputs=True)

    def test_wrong_resume_or_nonexact_output_fails_closed(self) -> None:
        selection = _selection()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = root / "packet"
            durable = root / "durable"
            _write_packet(packet, selection)
            durable.mkdir()
            selection_path = durable / "selection.json"
            invocation = canonical_generation_invocation(
                manifest_path=durable / "manifest.jsonl",
                audit_path=durable / "audit.json",
                dataset_root=root / "raw" / "data",
                raw_inventory_path=durable / "raw.json",
                output_root=packet,
                selection_path=selection_path,
                selection_sha256=SELECTION_SHA256,
            )
            kwargs = {
                "output_root": packet,
                "selection_path": selection_path,
                "expected_selection_sha256": SELECTION_SHA256,
                "code_identity": {
                    "code_commit": COMMIT,
                    "task_root": "pipelines/not_ready/Task_434_fixture",
                    "task_tree_sha256": "1" * 64,
                    "dependency_lock_path": "fixture/requirements.txt",
                    "dependency_lock_sha256": "2" * 64,
                },
                "environment": {"fixture": True},
                "invocation": invocation,
                "sealed_at_utc": "2026-09-05T00:00:00Z",
            }
            bad_resume = _generation_result(selection, packet)
            bad_resume["written"] = 1
            bad_resume["skipped"] = 7
            with mock.patch(
                "src.pipeline.run_manifest.verify_selection_publication",
                return_value=selection,
            ), self.assertRaisesRegex(PrepublicationError, "8/8 exact-byte"):
                seal_gate_b_prepublication(
                    durable / "bad-resume.json",
                    generation_result=bad_resume,
                    **kwargs,
                )

            def dirty_checkout() -> None:
                raise PrepublicationError("checkout became dirty before marker")

            uncommitted = durable / "dirty-before-marker.json"
            with mock.patch(
                "src.pipeline.run_manifest.verify_selection_publication",
                return_value=selection,
            ), self.assertRaisesRegex(PrepublicationError, "dirty before marker"):
                seal_gate_b_prepublication(
                    uncommitted,
                    generation_result=_generation_result(selection, packet),
                    precommit_check=dirty_checkout,
                    **kwargs,
                )
            self.assertTrue(uncommitted.is_file())
            self.assertFalse(
                uncommitted.with_name(f"{uncommitted.name}.commit.json").exists()
            )

            stale_inventory = _generation_result(selection, packet)
            changed_media = (
                packet / selection["entries"][0]["sample_id"] / "target_video.mp4"
            )
            changed_media.write_bytes(b"changed-after-second-pass")
            with mock.patch(
                "src.pipeline.run_manifest.verify_selection_publication",
                return_value=selection,
            ), self.assertRaisesRegex(
                PrepublicationError, "changed after the exact-byte second-pass"
            ):
                seal_gate_b_prepublication(
                    durable / "stale-second-pass.json",
                    generation_result=stale_inventory,
                    **kwargs,
                )
            changed_media.write_bytes(b"target-mp4")

            (packet / "unexpected").mkdir()
            with mock.patch(
                "src.pipeline.run_manifest.verify_selection_publication",
                return_value=selection,
            ), self.assertRaisesRegex(PrepublicationError, "exact eight-sample"):
                seal_gate_b_prepublication(
                    durable / "extra-output.json",
                    generation_result=_generation_result(selection, packet),
                    **kwargs,
                )


if __name__ == "__main__":
    unittest.main()
