from __future__ import annotations

import csv
import copy
import hashlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from src.pipeline import generation
from src.pipeline.acquisition import EXPECTED_TAGS, RAW_BUCKET, RAW_KEY_PREFIX
from src.pipeline.config import EXPECTED_GEOMETRY, FULL_EVENT_FRAMES, MODALITIES, RAW_PREFIX
from src.pipeline.contracts import validate_model_visible_metadata
from src.pipeline.generation import (
    GenerationError,
    SourceArrays,
    build_metadata,
    decode_rgb_video,
    encode_h264_video,
    generate_from_manifest_publication,
    open_verified_source_snapshot,
    read_candidate_arrays,
    render_candidate,
    scan_candidate_sources,
    validate_decoded_equivalence,
    validate_sample_directory,
    write_rendered_sample,
)
from src.pipeline.raw_inventory import (
    RAW_INVENTORY_PUBLICATION_PROTOCOL,
    RAW_INVENTORY_SCHEMA,
    RawInventoryEntry,
)
from src.pipeline.rendering import render_vil_sequence
from src.pipeline.source import build_manifest, catalog_candidates


COMMIT = "a" * 40
RECEIPT_SHA256 = "c" * 64
FIELDS = [
    "id",
    "file_name",
    "file_index",
    "img_type",
    "time_utc",
    "minute_offsets",
    "size_x",
    "size_y",
    "height_m",
    "width_m",
    "pct_missing",
    "data_min",
    "data_max",
    "llcrnrlat",
    "llcrnrlon",
    "urcrnrlat",
    "urcrnrlon",
]


def _source_row(event_id: str, modality: str) -> dict[str, str]:
    size = "384" if modality == "vil" else "192"
    return {
        "id": event_id,
        "file_name": f"{modality}/2018/SEVIR_{modality.upper()}_TEST_2018.h5",
        "file_index": "7",
        "img_type": modality,
        "time_utc": "2018-06-01 12:00:00",
        "minute_offsets": ":".join(str(-120 + 5 * index) for index in range(49)),
        "size_x": size,
        "size_y": size,
        "height_m": "384000",
        "width_m": "384000",
        "pct_missing": "0",
        "data_min": "0",
        "data_max": "255",
        "llcrnrlat": "30",
        "llcrnrlon": "-100",
        "urcrnrlat": "34",
        "urcrnrlon": "-96",
    }


def _candidate() -> dict[str, object]:
    with tempfile.TemporaryDirectory() as directory:
        catalog = Path(directory) / "CATALOG.csv"
        with catalog.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(
                [_source_row("E1", modality) for modality in MODALITIES]
            )
        candidates, _ = catalog_candidates(catalog, expected_sha256=None)
    return candidates[0]


def _arrays() -> SourceArrays:
    frame_ramp = np.arange(FULL_EVENT_FRAMES, dtype=np.int16)[None, None, :]
    ir_shape = (*EXPECTED_GEOMETRY["ir069"], FULL_EVENT_FRAMES)
    ir069 = np.full(ir_shape, -6000, dtype=np.int16) + frame_ramp
    ir107 = np.full(ir_shape, -3000, dtype=np.int16) + frame_ramp
    y = np.arange(EXPECTED_GEOMETRY["vil"][0], dtype=np.uint16)[:, None, None]
    t = np.arange(FULL_EVENT_FRAMES, dtype=np.uint16)[None, None, :]
    vil = ((y + t) % 256).astype(np.uint8)
    vil = np.broadcast_to(vil, (*EXPECTED_GEOMETRY["vil"], FULL_EVENT_FRAMES)).copy()
    return SourceArrays(ir069=ir069, ir107=ir107, vil=vil)


def _raw_identity(file_name: str, byte_count: int, digest: str) -> dict[str, object]:
    relative_key = f"data/{file_name}"
    return {
        "file_name": file_name,
        "bytes": byte_count,
        "sha256": digest,
        "source": {
            "bucket": "sevir",
            "key": relative_key,
            "etag": "1" * 32,
            "last_modified": "2018-06-01T12:00:00Z",
        },
        "raw": {
            "bucket": RAW_BUCKET,
            "key": RAW_KEY_PREFIX + relative_key,
            "version_id": f"fixture version/{file_name}",
            "etag": "2" * 32,
            "checksum_sha256": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
            "checksum_type": "FULL_OBJECT",
            "server_side_encryption": "AES256",
            "tags": dict(EXPECTED_TAGS),
        },
    }


def _raw_entries(candidate: dict[str, object]) -> dict[str, RawInventoryEntry]:
    entries: dict[str, RawInventoryEntry] = {}
    for index, modality in enumerate(MODALITIES, start=1):
        file_name = candidate["modalities"][modality]["file_name"]
        identity = _raw_identity(file_name, 1, format(index, "x") * 64)
        source = identity["source"]
        raw = identity["raw"]
        entries[file_name] = RawInventoryEntry(
            file_name=file_name,
            bytes=1,
            sha256=identity["sha256"],
            source_bucket=source["bucket"],
            source_key=source["key"],
            source_etag=source["etag"],
            source_last_modified=source["last_modified"],
            raw_bucket=raw["bucket"],
            raw_key=raw["key"],
            raw_version_id=raw["version_id"],
            raw_etag=raw["etag"],
            raw_checksum_sha256=raw["checksum_sha256"],
            raw_checksum_type=raw["checksum_type"],
            raw_server_side_encryption=raw["server_side_encryption"],
            raw_tags=raw["tags"],
        )
    return entries


def _write_inventory(
    path: Path,
    dataset_root: Path,
    candidate: dict[str, object],
    *,
    manifest_sha256: str = "b" * 64,
) -> str:
    files = sorted(
        candidate["modalities"][modality]["file_name"] for modality in MODALITIES
    )
    value = {
        "schema_version": RAW_INVENTORY_SCHEMA,
        "dataset": "SEVIR",
        "canonical_raw_prefix": RAW_PREFIX,
        "acquisition_receipt_sha256": RECEIPT_SHA256,
        "source_manifest_sha256": manifest_sha256,
        "entries": [
            _raw_identity(
                file_name,
                (dataset_root / file_name).stat().st_size,
                hashlib.sha256((dataset_root / file_name).read_bytes()).hexdigest(),
            )
            for file_name in files
        ],
    }
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    marker = {
        "schema_version": "1.0",
        "protocol": RAW_INVENTORY_PUBLICATION_PROTOCOL,
        "state": "COMMITTED",
        "inventory": {
            "file": path.name,
            "bytes": len(payload),
            "sha256": digest,
        },
    }
    path.with_name(f"{path.name}.commit.json").write_bytes(
        (json.dumps(marker, indent=2, sort_keys=True) + "\n").encode()
    )
    return digest


class _FakeDataset:
    def __init__(self, values: dict[int, object]) -> None:
        self._values = values
        first = next(iter(values.values()))
        if isinstance(first, np.ndarray):
            self.shape = (max(values) + 1, *first.shape)
            self.dtype = first.dtype
        else:
            self.shape = (max(values) + 1,)
            self.dtype = np.asarray(list(values.values())).dtype

    def __getitem__(self, index: int) -> object:
        return self._values[index]


class _FakeHandle:
    def __init__(self, payload: dict[str, _FakeDataset]) -> None:
        self._payload = payload

    def __enter__(self) -> "_FakeHandle":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def __contains__(self, key: str) -> bool:
        return key in self._payload

    def __getitem__(self, key: str) -> _FakeDataset:
        return self._payload[key]


class _FakeH5py:
    def __init__(self, arrays: SourceArrays) -> None:
        self._arrays = {
            "ir069": arrays.ir069,
            "ir107": arrays.ir107,
            "vil": arrays.vil,
        }

    def File(self, path: Path, _mode: str) -> _FakeHandle:  # noqa: N802
        path_text = str(path)
        modality = next(name for name in MODALITIES if f"/{name}/" in path_text)
        return _FakeHandle(
            {
                "id": _FakeDataset({7: b"E1"}),
                modality: _FakeDataset({7: self._arrays[modality]}),
            }
        )


class GateBGenerationTests(unittest.TestCase):

    def test_metadata_retains_producing_implementation_version(self) -> None:
        candidate = _candidate()
        metadata = generation._expected_metadata(candidate, commit=COMMIT, raw_entries=_raw_entries(candidate))
        self.assertEqual(metadata["pipeline"]["version"], "0.3.5-gate-b-prompt")
        self.assertEqual(metadata["pipeline"]["commit"], COMMIT)

    def test_complete_pair_encodes_to_49_frames_in_under_ten_seconds(self) -> None:
        input_frames, target_frames = generation.render_candidate(_arrays())
        with tempfile.TemporaryDirectory() as directory:
            for role, frames in (("input", input_frames), ("target", target_frames)):
                path = Path(directory) / f"{role}_video.mp4"
                encode_h264_video(frames, path)
                probe = generation.probe_video(path)
                generation._validate_probe(probe, role=role, width=frames.shape[2], height=frames.shape[1])
                self.assertEqual(probe["num_frames"], 49)
                self.assertEqual(probe["fps"], 5.0)
                self.assertAlmostEqual(probe["duration_seconds"], 9.8, places=4)
                self.assertLessEqual(probe["duration_seconds"], 10.0)
                for duration in (24.5, 10.1, float("nan")):
                    with self.subTest(role=role, duration=duration), self.assertRaisesRegex(GenerationError, "duration"):
                        generation._validate_probe(dict(probe, duration_seconds=duration), role=role, width=frames.shape[2], height=frames.shape[1])

    def test_palette_lookup_matches_exact_distance_oracle(self) -> None:
        rng = np.random.default_rng(434)
        frames = rng.integers(0, 256, size=(2, 7, 9, 3), dtype=np.uint8)
        palette = np.asarray(generation.VIL_PALETTE_COLORS, dtype=np.int32)
        expected = np.argmin(
            np.sum(
                (frames.astype(np.int32)[..., None, :] - palette) ** 2,
                axis=-1,
            ),
            axis=-1,
        )
        observed = generation._vil_class_lookup()[generation._packed_rgb24(frames)]
        np.testing.assert_array_equal(observed, expected)

    def test_formal_generation_cannot_use_unbound_arbitrary_ordinals(self) -> None:
        with self.assertRaisesRegex(
            GenerationError, "formal generation cannot use bare ordinals"
        ):
            generate_from_manifest_publication(
                Path("manifest.jsonl"),
                Path("audit.json"),
                Path("dataset"),
                Path("validation"),
                Path("inventory.json"),
                commit=COMMIT,
                ordinals=[1],
            )

    def test_frozen_first_n_repeats_same_candidates_and_keeps_full_preflight(self) -> None:
        candidates=tuple({'ordinal':i,'sample_id':f'sample-{i}'} for i in range(5))
        publication=SimpleNamespace(candidates=candidates,audit={'manifest_sha256':'b'*64},render_contract_sha256='c'*64)
        snapshot=SimpleNamespace(entries={},inventory_sha256='d'*64,acquisition_receipt_sha256='e'*64)
        @contextmanager
        def opened(*args,**kwargs): yield snapshot
        existing=set()
        def write(row,*args,**kwargs):
            kwargs['observed_file_inventory'].update({n:{'bytes':1,'sha256':'f'*64} for n in generation.REQUIRED_SAMPLE_FILES})
            status='skipped' if row['ordinal'] in existing else 'written'
            existing.add(row['ordinal'])
            return status,Path(row['sample_id'])
        with mock.patch.object(generation,'verify_manifest_publication',return_value=publication), mock.patch.object(generation,'open_verified_source_snapshot',side_effect=opened), mock.patch.object(generation,'scan_candidate_sources',return_value={'candidate_count':5}) as scan, mock.patch.object(generation,'read_candidate_arrays',return_value=object()), mock.patch.object(generation,'render_candidate',return_value=(object(),object())), mock.patch.object(generation,'write_rendered_sample',side_effect=write):
            kwargs=dict(commit=COMMIT,num_samples=2)
            paths=[Path(n) for n in ('manifest','audit','dataset','output','inventory')]
            first=generate_from_manifest_publication(*paths,**kwargs)
            second=generate_from_manifest_publication(*paths,**kwargs)
        self.assertEqual(first['sample_ids'],['sample-0','sample-1'])
        self.assertEqual(second['sample_ids'],first['sample_ids'])
        self.assertEqual((first['written'],second['written'],second['skipped']),(2,0,2))
        self.assertEqual(existing,{0,1})
        self.assertEqual(scan.call_args.args[0],candidates)

    def test_cli_defaults_and_first_n_mode(self) -> None:
        script=Path(__file__).resolve().parents[1]/'scripts/generate.py'
        spec=importlib.util.spec_from_file_location('task434_cli_first_n',script)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        for argv,expected_n,expected_full in ((['generate.py','--num-samples','5'],5,False),(['generate.py'],None,True)):
            with self.subTest(argv=argv),mock.patch('sys.argv',argv),mock.patch.dict(os.environ,{'TASK434_RUNTIME_ROOT':'/configured/task434'},clear=True),mock.patch.object(module,'resolve_clean_commit',return_value=COMMIT),mock.patch.object(module,'generate_from_manifest_publication',return_value={}) as generate,redirect_stdout(io.StringIO()):
                self.assertEqual(module.main(),0)
                self.assertEqual(generate.call_args.kwargs['num_samples'],expected_n)
                self.assertEqual(generate.call_args.kwargs['full_generation'],expected_full)
                self.assertEqual(generate.call_args.args[0],Path('/configured/task434/durable/task434.jsonl'))
        for argv in (['generate.py','--num-samples','-1'],['generate.py','--num-samples','1','--full'],['generate.py','--selection','s.json','--num-samples','1']):
            with self.subTest(argv=argv),mock.patch('sys.argv',argv),self.assertRaises(SystemExit):module.main()

    def test_generate_cli_passes_formal_full_mode_to_library(self) -> None:
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "generate.py"
        spec = importlib.util.spec_from_file_location(
            "task434_generate_cli_regression", script_path
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = SimpleNamespace(
            workers=4,
            num_samples=None,
            dry_run=False,
            selection=None,
            selection_sha256=None,
            full=True,
            catalog=None,
            allow_unfrozen_catalog=False,
            manifest=Path("manifest.jsonl"),
            audit_output=Path("audit.json"),
            dataset_root=Path("dataset"),
            raw_inventory=Path("inventory.json"),
            output_root=Path("full"),
        )
        with mock.patch.object(module, "parse_args", return_value=args), mock.patch.object(
            module, "resolve_clean_commit", return_value=COMMIT
        ), mock.patch.object(
            module,
            "generate_from_manifest_publication",
            return_value={"candidate_count": 1},
        ) as generate, redirect_stdout(io.StringIO()):
            self.assertEqual(module.main(), 0)
        generate.assert_called_once()
        self.assertTrue(generate.call_args.kwargs["full_generation"])
        self.assertEqual(generate.call_args.kwargs["workers"], 4)

    def test_gate_b_generation_plumbs_exact_selection_binding_to_every_sample(self) -> None:
        candidates = tuple(
            {"ordinal": ordinal, "sample_id": f"selected-{ordinal}"}
            for ordinal in range(8)
        )
        bindings = {
            ordinal: {
                "schema_version": generation.GATE_B_SELECTION_BINDING_SCHEMA,
                "selection_sha256": "7" * 64,
                "entry_sha256": f"{ordinal + 1:064x}",
            }
            for ordinal in range(8)
        }
        publication = SimpleNamespace(
            candidates=candidates,
            audit={"manifest_sha256": "b" * 64},
            render_contract_sha256="c" * 64,
        )
        snapshot = SimpleNamespace(
            entries={},
            inventory_sha256="d" * 64,
            acquisition_receipt_sha256="f" * 64,
        )

        @contextmanager
        def opened_snapshot(*_args, **_kwargs):
            yield snapshot

        observed_bindings: dict[int, object] = {}

        def write_sample(candidate, *_args, **kwargs):
            observed_bindings[candidate["ordinal"]] = kwargs["selection_binding"]
            kwargs["observed_file_inventory"].update(
                {
                    name: {"bytes": 1, "sha256": f"{index:064x}"}
                    for index, name in enumerate(
                        sorted(generation.REQUIRED_SAMPLE_FILES), start=1
                    )
                }
            )
            return "written", Path("/validation") / candidate["sample_id"]

        with mock.patch.object(
            generation, "verify_manifest_publication", return_value=publication
        ), mock.patch.object(
            generation,
            "_resolve_gate_b_selection",
            return_value=(list(candidates), bindings, "7" * 64),
        ) as resolve, mock.patch.object(
            generation,
            "open_verified_source_snapshot",
            side_effect=opened_snapshot,
        ), mock.patch.object(
            generation,
            "scan_candidate_sources",
            return_value={
                "candidate_count": 8,
                "source_object_count": 3,
                "verified_binding_count": 24,
                "verified_tensor_count": 24,
            },
        ), mock.patch.object(
            generation, "read_candidate_arrays", return_value=SimpleNamespace()
        ), mock.patch.object(
            generation, "render_candidate", return_value=(object(), object())
        ), mock.patch.object(
            generation, "write_rendered_sample", side_effect=write_sample
        ):
            result = generate_from_manifest_publication(
                Path("manifest.jsonl"),
                Path("audit.json"),
                Path("dataset"),
                Path("validation"),
                Path("inventory.json"),
                commit=COMMIT,
                selection_path=Path("selection.json"),
                expected_selection_sha256="7" * 64,
                expected_raw_inventory_sha256="d" * 64,
                expected_acquisition_receipt_sha256="f" * 64,
            )
        resolve.assert_called_once()
        self.assertEqual(observed_bindings, bindings)
        self.assertEqual(result["candidate_count"], 8)
        self.assertEqual(result["gate_b_selection_sha256"], "7" * 64)
        self.assertEqual(len(result["output_inventory"]), 32)
        self.assertRegex(result["output_inventory_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(
            set(result["gate_b_selection_entry_sha256"]),
            {candidate["sample_id"] for candidate in candidates},
        )

    def test_sparse_vil_echo_cannot_be_erased(self) -> None:
        background = np.asarray((77, 77, 77), dtype=np.uint8)
        echo = np.asarray((40, 190, 40), dtype=np.uint8)
        expected = np.broadcast_to(
            background,
            (FULL_EVENT_FRAMES, 384, 384, 3),
        ).copy()
        expected[:, 120:144, 180:204] = echo
        erased = np.broadcast_to(background, expected.shape).copy()
        with tempfile.TemporaryDirectory() as directory:
            encoded = Path(directory) / "target_video.mp4"
            encode_h264_video(expected, encoded)
            decoded = decode_rgb_video(
                encoded,
                width=384,
                height=384,
                num_frames=FULL_EVENT_FRAMES,
            )
            validate_decoded_equivalence(decoded, expected, role="target")

            single_pixel = np.broadcast_to(background, expected.shape).copy()
            single_pixel[:, 192, 192] = echo
            encode_h264_video(single_pixel, encoded)
            decoded_single_pixel = decode_rgb_video(
                encoded,
                width=384,
                height=384,
                num_frames=FULL_EVENT_FRAMES,
            )
            validate_decoded_equivalence(
                decoded_single_pixel,
                single_pixel,
                role="target",
            )
            invented = single_pixel.copy()
            invented[:, 40:64, 40:64] = echo
            with self.assertRaisesRegex(
                GenerationError, "invents a visible VIL echo|locally corrupted"
            ):
                validate_decoded_equivalence(
                    invented,
                    single_pixel,
                    role="target",
                )
        with self.assertRaisesRegex(
            GenerationError, "visible VIL echo|locally corrupted"
        ):
            validate_decoded_equivalence(erased, expected, role="target")

    def test_hdf5_reader_binds_event_id_index_shape_and_dtype(self) -> None:
        candidate = _candidate()
        arrays = _arrays()
        with tempfile.TemporaryDirectory() as directory:
            dataset_root = Path(directory)
            for modality in MODALITIES:
                path = dataset_root / candidate["modalities"][modality]["file_name"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"hdf5 fixture opened by fake module")
            observed = read_candidate_arrays(
                candidate,
                dataset_root,
                h5py_module=_FakeH5py(arrays),
            )
            preflight = scan_candidate_sources(
                [candidate],
                dataset_root,
                h5py_module=_FakeH5py(arrays),
            )
        self.assertEqual(observed.ir069.shape, arrays.ir069.shape)
        self.assertEqual(observed.ir107.shape, arrays.ir107.shape)
        self.assertEqual(observed.vil.dtype, np.uint8)
        self.assertEqual(
            preflight,
            {
                "candidate_count": 1,
                "source_object_count": 3,
                "verified_binding_count": 3,
                "verified_tensor_count": 3,
            },
        )

        invalid = SourceArrays(
            ir069=arrays.ir069.astype(np.float32),
            ir107=arrays.ir107,
            vil=arrays.vil,
        )
        with tempfile.TemporaryDirectory() as directory:
            dataset_root = Path(directory)
            for modality in MODALITIES:
                path = dataset_root / candidate["modalities"][modality]["file_name"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"hdf5 fixture opened by fake module")
            with self.assertRaisesRegex(GenerationError, "expected int16"):
                read_candidate_arrays(
                    candidate,
                    dataset_root,
                    h5py_module=_FakeH5py(invalid),
                )

    def test_raw_inventory_snapshot_is_required_and_path_replacement_cannot_mix(self) -> None:
        candidate = _candidate()
        arrays = _arrays()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for modality in MODALITIES:
                path = root / candidate["modalities"][modality]["file_name"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"inventoried-object")
            inventory = root / "raw-inventory.json"
            digest = _write_inventory(inventory, root, candidate)
            with self.assertRaisesRegex(GenerationError, "FROZEN_RAW_INVENTORY"):
                with open_verified_source_snapshot(
                    [candidate],
                    root,
                    inventory,
                    expected_inventory_sha256=None,
                    expected_acquisition_receipt_sha256=RECEIPT_SHA256,
                    source_manifest_sha256="b" * 64,
                    h5py_module=_FakeH5py(arrays),
                ):
                    pass
            with open_verified_source_snapshot(
                [candidate],
                root,
                inventory,
                expected_inventory_sha256=digest,
                expected_acquisition_receipt_sha256=RECEIPT_SHA256,
                source_manifest_sha256="b" * 64,
                h5py_module=_FakeH5py(arrays),
            ) as snapshot:
                preflight = scan_candidate_sources([candidate], root, snapshot=snapshot)
                for modality in MODALITIES:
                    path = root / candidate["modalities"][modality]["file_name"]
                    replacement = path.with_name(".replacement")
                    replacement.write_bytes(b"replacement-object")
                    os.replace(replacement, path)
                observed = read_candidate_arrays(candidate, root, snapshot=snapshot)
                self.assertEqual(preflight["verified_tensor_count"], 3)
                np.testing.assert_array_equal(observed.ir069, arrays.ir069)

    def test_generator_accepts_only_an_explicitly_trusted_fixture_inventory(self) -> None:
        arrays = _arrays()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = root / "CATALOG.csv"
            with catalog.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows([_source_row("E1", modality) for modality in MODALITIES])
            manifest = root / "manifest.jsonl"
            audit_path = root / "audit.json"
            audit = build_manifest(
                catalog, manifest, audit_path, expected_sha256=None
            )
            candidate = catalog_candidates(catalog, expected_sha256=None)[0][0]
            dataset_root = root / "dataset"
            for modality in MODALITIES:
                path = dataset_root / candidate["modalities"][modality]["file_name"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"trusted-fixture-object")
            inventory = root / "raw-inventory.json"
            digest = _write_inventory(
                inventory,
                dataset_root,
                candidate,
                manifest_sha256=audit["manifest_sha256"],
            )
            result = generate_from_manifest_publication(
                manifest,
                audit_path,
                dataset_root,
                root / "output",
                inventory,
                commit=COMMIT,
                require_frozen_catalog=False,
                expected_raw_inventory_sha256=digest,
                expected_acquisition_receipt_sha256=RECEIPT_SHA256,
                h5py_module=_FakeH5py(arrays),
            )
            self.assertEqual(result["written"], 1)
            self.assertEqual(result["raw_inventory_sha256"], digest)
            self.assertEqual(result["acquisition_receipt_sha256"], RECEIPT_SHA256)

    def test_full_preflight_actually_reads_every_tensor(self) -> None:
        candidate = _candidate()
        arrays = _arrays()

        class UnreadableDataset(_FakeDataset):
            def __getitem__(self, index: int) -> object:
                raise OSError("corrupt tensor chunk")

        class UnreadableH5(_FakeH5py):
            def File(self, path: Path, _mode: str) -> _FakeHandle:  # noqa: N802
                modality = next(name for name in MODALITIES if f"/{name}/" in str(path))
                return _FakeHandle(
                    {
                        "id": _FakeDataset({7: b"E1"}),
                        modality: UnreadableDataset({7: getattr(arrays, modality)}),
                    }
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for modality in MODALITIES:
                path = root / candidate["modalities"][modality]["file_name"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            with self.assertRaisesRegex(GenerationError, "cannot read .* tensor"):
                scan_candidate_sources([candidate], root, h5py_module=UnreadableH5(arrays))

    def test_fingerprint_is_stable_when_only_assigned_ordinal_changes(self) -> None:
        first = _candidate()
        second = copy.deepcopy(first)
        second["ordinal"] = 1
        second["sample_id"] = (
            "Task_434_dual_ir_satellite_to_radar_video_translation_000000001"
        )
        input_probe = {
            "file": "input_video.mp4", "width": 768, "height": 384,
            "fps": 5.0, "num_frames": 49,
        }
        target_probe = {
            "file": "target_video.mp4", "width": 768, "height": 768,
            "fps": 5.0, "num_frames": 49,
        }
        raw_entries = _raw_entries(first)
        first_metadata = build_metadata(
            first,
            input_probe=input_probe,
            target_probe=target_probe,
            commit=COMMIT,
            raw_entries=raw_entries,
        )
        second_metadata = build_metadata(
            second,
            input_probe=input_probe,
            target_probe=target_probe,
            commit=COMMIT,
            raw_entries=raw_entries,
        )
        expected_vil_file = first["modalities"]["vil"]["file_name"]
        self.assertEqual(
            first_metadata["source"]["uri"],
            "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
            "Task_434_dual_ir_satellite_to_radar_video_translation_data-pipeline/"
            f"data/{expected_vil_file}?versionId=fixture%20version%2F{expected_vil_file.replace('/', '%2F')}",
        )
        self.assertNotIn("s3://sevir", json.dumps(first_metadata, sort_keys=True))
        public_source = copy.deepcopy(first_metadata)
        public_source["source"]["uri"] = f"s3://sevir/data/{expected_vil_file}"
        with self.assertRaisesRegex(ValueError, "canonical Task 434 Raw"):
            validate_model_visible_metadata(public_source)
        canonical_uri = first_metadata["source"]["uri"]
        invalid_uris = (
            canonical_uri.split("?", 1)[0],
            canonical_uri + "&versionId=second",
            canonical_uri.replace("versionId=", "VersionId="),
            canonical_uri.replace("/data/vil/", "/data/../vil/"),
            canonical_uri.replace(".h5?", ".txt?"),
        )
        for invalid_uri in invalid_uris:
            with self.subTest(invalid_uri=invalid_uri), self.assertRaises(ValueError):
                validate_model_visible_metadata({"source": {"uri": invalid_uri}})
        mismatched_source = copy.deepcopy(first_metadata)
        mismatched_source["source"]["uri"] = mismatched_source["optional"][
            "modalities"
        ]["ir069"]["raw_uri"]
        with self.assertRaisesRegex(ValueError, "must equal the VIL Raw URI"):
            validate_model_visible_metadata(mismatched_source)
        self.assertNotIn("candidate_ordinal", first_metadata["optional"])
        self.assertEqual(
            first_metadata["identity"]["sample_fingerprint"],
            second_metadata["identity"]["sample_fingerprint"],
        )

        selection_binding = {
            "schema_version": generation.GATE_B_SELECTION_BINDING_SCHEMA,
            "selection_sha256": "7" * 64,
            "entry_sha256": "8" * 64,
        }
        bound_metadata = build_metadata(
            first,
            input_probe=input_probe,
            target_probe=target_probe,
            commit=COMMIT,
            raw_entries=raw_entries,
            selection_binding=selection_binding,
        )
        self.assertNotIn("gate_b_selection", bound_metadata["optional"])
        self.assertEqual(
            bound_metadata["identity"]["sample_fingerprint"],
            first_metadata["identity"]["sample_fingerprint"],
        )
        changed_run = build_metadata(
            first,
            input_probe=input_probe,
            target_probe=target_probe,
            commit="b" * 40,
            raw_entries=raw_entries,
            selection_binding={
                "schema_version": generation.GATE_B_SELECTION_BINDING_SCHEMA,
                "selection_sha256": "9" * 64,
                "entry_sha256": "a" * 64,
            },
        )
        self.assertEqual(changed_run["pipeline"]["commit"], "b" * 40)
        self.assertNotEqual(changed_run["pipeline"], bound_metadata["pipeline"])
        self.assertEqual(changed_run["optional"], bound_metadata["optional"])
        self.assertEqual(
            changed_run["identity"]["sample_fingerprint"],
            bound_metadata["identity"]["sample_fingerprint"],
        )
        self.assertNotIn("encoded_sum", json.dumps(bound_metadata, sort_keys=True))
        self.assertNotIn("selection_order", json.dumps(bound_metadata, sort_keys=True))
        invalid_binding = dict(selection_binding)
        invalid_binding["selection_sha256"] = "not-a-digest"
        with self.assertRaisesRegex(GenerationError, "selection_sha256"):
            build_metadata(
                first,
                input_probe=input_probe,
                target_probe=target_probe,
                commit=COMMIT,
                raw_entries=raw_entries,
                selection_binding=invalid_binding,
            )

    def test_decoded_oracle_rejects_local_corruption_and_frame_exchange(self) -> None:
        input_frames, target_frames = render_candidate(_arrays())
        bad_input = input_frames.copy()
        bad_input[0, 100:200, 100:200] = np.uint8(255)
        bad_target = target_frames.copy()
        bad_target[0, 100:180, 100:180] = np.asarray((40, 190, 40), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input_video.mp4"
            target_path = Path(directory) / "target_video.mp4"
            encode_h264_video(bad_input, input_path)
            encode_h264_video(bad_target, target_path)
            decoded_input = decode_rgb_video(
                input_path, width=768, height=384, num_frames=FULL_EVENT_FRAMES
            )
            decoded_target = decode_rgb_video(
                target_path, width=768, height=768, num_frames=FULL_EVENT_FRAMES
            )
            with self.assertRaisesRegex(GenerationError, "rendered IR source"):
                validate_decoded_equivalence(decoded_input, input_frames, role="input")
            with self.assertRaisesRegex(GenerationError, "locally corrupted"):
                validate_decoded_equivalence(decoded_target, target_frames, role="target")
            exchanged_target = target_frames.copy()
            exchanged_target[[0, 1]] = exchanged_target[[1, 0]]
            encode_h264_video(exchanged_target, target_path)
            decoded_exchange = decode_rgb_video(
                target_path, width=768, height=768, num_frames=FULL_EVENT_FRAMES
            )
            with self.assertRaisesRegex(GenerationError, "temporally reordered"):
                validate_decoded_equivalence(
                    decoded_exchange, target_frames, role="target"
                )

    def test_render_and_four_file_write_resume_validate(self) -> None:
        candidate = _candidate()
        input_frames, target_frames = render_candidate(_arrays())
        self.assertEqual(input_frames.shape, (49, 384, 768, 3))
        self.assertEqual(target_frames.shape, (49, 768, 768, 3))
        native_target = render_vil_sequence(_arrays().vil)
        for y_offset in (0, 1):
            for x_offset in (0, 1):
                np.testing.assert_array_equal(
                    target_frames[:, y_offset::2, x_offset::2], native_target
                )

        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            raw_entries = _raw_entries(candidate)
            status, destination = write_rendered_sample(
                candidate,
                input_frames,
                target_frames,
                output_root,
                commit=COMMIT,
                raw_entries=raw_entries,
            )
            self.assertEqual(status, "written")
            metadata = validate_sample_directory(
                destination,
                expected_commit=COMMIT,
                expected_sample_id=candidate["sample_id"],
                expected_input_frames=input_frames,
                expected_target_frames=target_frames,
            )
            self.assertEqual(metadata["media"]["input"]["width"], 768)
            self.assertEqual(metadata["media"]["target"]["width"], 768)
            self.assertEqual(metadata["media"]["target"]["height"], 768)
            self.assertEqual(metadata["media"]["input"]["num_frames"], 49)
            self.assertEqual(metadata["media"]["target"]["num_frames"], 49)
            self.assertEqual(
                set(metadata["optional"]["modalities"]),
                set(MODALITIES),
            )
            self.assertTrue(
                {
                    "catalog_sha256",
                    "source_manifest_sha256",
                    "render_contract_sha256",
                    "review_fps",
                    "input_panel_order",
                }.isdisjoint(metadata["optional"])
            )
            self.assertNotIn("candidate_ordinal", metadata["optional"])
            validate_model_visible_metadata(metadata)

            resumed, resumed_destination = write_rendered_sample(
                candidate,
                input_frames,
                target_frames,
                output_root,
                commit=COMMIT,
                raw_entries=raw_entries,
            )
            self.assertEqual(resumed, "skipped")
            self.assertEqual(resumed_destination, destination)

            metadata_path = destination / "metadata.json"
            pristine_metadata = metadata_path.read_text(encoding="utf-8")
            metadata_path.write_text(
                json.dumps(json.loads(pristine_metadata), separators=(",", ":")),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(GenerationError, "canonical encoding"):
                write_rendered_sample(
                    candidate,
                    input_frames,
                    target_frames,
                    output_root,
                    commit=COMMIT,
                    raw_entries=raw_entries,
                )
            metadata_path.write_text(pristine_metadata, encoding="utf-8")

            tampered = json.loads(pristine_metadata)
            tampered["pipeline"]["name"] = "wrong-producer"
            tampered["pipeline"]["version"] = "99.0-tampered"
            metadata_path.write_bytes(generation._metadata_bytes(tampered))
            with self.assertRaisesRegex(GenerationError, "exact expected metadata"):
                write_rendered_sample(
                    candidate,
                    input_frames,
                    target_frames,
                    output_root,
                    commit=COMMIT,
                    raw_entries=raw_entries,
                )
            metadata_path.write_text(pristine_metadata, encoding="utf-8")

            target_path = destination / "target_video.mp4"
            pristine_target = target_path.read_bytes()
            with target_path.open("ab") as handle:
                handle.write(b"ignored-mp4-trailer")
            with self.assertRaisesRegex(GenerationError, "byte-identical"):
                write_rendered_sample(
                    candidate,
                    input_frames,
                    target_frames,
                    output_root,
                    commit=COMMIT,
                    raw_entries=raw_entries,
                )
            target_path.write_bytes(pristine_target)

            extra = destination / "unexpected"
            extra.mkdir()
            with self.assertRaisesRegex(GenerationError, "four-file contract"):
                validate_sample_directory(
                    destination,
                    expected_commit=COMMIT,
                    expected_sample_id=candidate["sample_id"],
                    expected_input_frames=input_frames,
                    expected_target_frames=target_frames,
                )
            extra.rmdir()

            linked = output_root / "linked-sample"
            linked.symlink_to(destination, target_is_directory=True)
            with self.assertRaisesRegex(GenerationError, "real directory"):
                validate_sample_directory(
                    linked,
                    expected_commit=COMMIT,
                    expected_sample_id=candidate["sample_id"],
                )

            wrong_target = np.zeros_like(target_frames)
            wrong_target[..., 0] = 255
            encode_h264_video(wrong_target, destination / "target_video.mp4")
            with self.assertRaisesRegex(GenerationError, "byte-identical"):
                write_rendered_sample(
                    candidate,
                    input_frames,
                    target_frames,
                    output_root,
                    commit=COMMIT,
                    raw_entries=raw_entries,
                )

    def test_incomplete_destination_is_not_a_resume_commit(self) -> None:
        candidate = _candidate()
        input_frames, target_frames = render_candidate(_arrays())
        raw_entries = _raw_entries(candidate)
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            destination = output_root / candidate["sample_id"]
            destination.mkdir()
            sentinel = destination / "prompt.txt"
            sentinel.write_text("interrupted writer\n", encoding="utf-8")

            with self.assertRaisesRegex(
                GenerationError, "no metadata commit marker"
            ):
                write_rendered_sample(
                    candidate,
                    input_frames,
                    target_frames,
                    output_root,
                    commit=COMMIT,
                    raw_entries=raw_entries,
                )
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "interrupted writer\n")
            self.assertFalse((destination / "metadata.json").exists())

    def test_directory_replacement_race_cannot_publish_foreign_directory(self) -> None:
        """Deterministically exercise the old precheck-to-rename attack window."""

        candidate = _candidate()
        input_frames, target_frames = render_candidate(_arrays())
        raw_entries = _raw_entries(candidate)
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            destination = output_root / candidate["sample_id"]
            displaced = output_root / "displaced-owned-directory"

            def fake_encode(_frames: np.ndarray):
                handle = tempfile.TemporaryFile(mode="w+b")
                handle.write(b"anonymous encoded bytes")
                handle.seek(0)
                return handle

            original_copy = generation._copy_descriptor_exclusive

            def replace_after_first_copy(
                source_descriptor: int,
                directory_descriptor: int,
                name: str,
            ) -> int:
                descriptor = original_copy(
                    source_descriptor, directory_descriptor, name
                )
                if name == "input_video.mp4":
                    destination.rename(displaced)
                    destination.mkdir()
                    (destination / "attacker-owned").write_text(
                        "must survive\n", encoding="utf-8"
                    )
                return descriptor

            with mock.patch.object(
                generation,
                "_encode_h264_to_anonymous_file",
                side_effect=fake_encode,
            ), mock.patch.object(
                generation,
                "_copy_descriptor_exclusive",
                side_effect=replace_after_first_copy,
            ):
                with self.assertRaisesRegex(
                    GenerationError, "sample directory entry changed"
                ):
                    write_rendered_sample(
                        candidate,
                        input_frames,
                        target_frames,
                        output_root,
                        commit=COMMIT,
                        raw_entries=raw_entries,
                    )

            self.assertEqual(
                (destination / "attacker-owned").read_text(encoding="utf-8"),
                "must survive\n",
            )
            self.assertFalse((destination / "metadata.json").exists())
            self.assertFalse((displaced / "metadata.json").exists())


if __name__ == "__main__":
    unittest.main()
