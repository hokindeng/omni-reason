"""Independent all-frame RV2V oracle, clean Input and reference-only query checks.

Does not import the generator or infer human approval. No cloud calls.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import unittest
import sys

import cv2
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
from core.metadata import validate_sample_directory
BASE = None
CACHE = None
REPORT = None
PREVIEW = None
EXPECTED_COMMIT = None
CATALOG = 'validation'
NUM_SAMPLES = None
ROOT = "s3://__OMNI_TV2V_BUCKET__/raw/M-78_ctc_2d/Fluo-N2DL-HeLa/train/Fluo-N2DL-HeLa/"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def ancestry_matches(track, query, rows):
    seen = set()
    cur = track
    while cur:
        if cur in seen or cur not in rows:
            raise ValueError("Cyclic/orphan annotation")
        seen.add(cur)
        if cur == query:
            return True
        cur = rows[cur][2]
    return False


class OracleTests(unittest.TestCase):
    def test_recursive_not_neighbors(self):
        rows = {1: (0, 2, 0), 2: (3, 5, 1), 3: (3, 9, 1), 4: (6, 9, 2),
                5: (6, 9, 2), 6: (0, 9, 0)}
        self.assertTrue(ancestry_matches(1, 1, rows))
        self.assertTrue(ancestry_matches(5, 1, rows))
        self.assertFalse(ancestry_matches(6, 1, rows))
        self.assertFalse(ancestry_matches(1, 2, rows))
        self.assertFalse(ancestry_matches(3, 2, rows))

    def test_bad_ancestry(self):
        with self.assertRaises(ValueError):
            ancestry_matches(1, 3, {1: (0, 1, 2), 2: (2, 3, 1)})
        with self.assertRaises(ValueError):
            ancestry_matches(1, 3, {1: (0, 1, 2)})

    def test_inclusive_transition(self):
        rows = {1: (0, 2, 0), 2: (3, 5, 1), 3: (3, 5, 1)}
        def at(t):
            return {i for i, (b, e, _) in rows.items() if b <= t <= e and ancestry_matches(i, 1, rows)}
        self.assertEqual(at(2), {1})
        self.assertEqual(at(3), {2, 3})


def verify():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(OracleTests)
    assert unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
    ledger_name, selection_name = (('source-ledger.json','validation-candidates.json') if CATALOG == 'validation'
                                    else ('hela-source-ledger.json','hela-census-candidates.json'))
    ledger_bytes = (TASK_ROOT / 'config' / ledger_name).read_bytes()
    selection_bytes = (TASK_ROOT / 'config' / selection_name).read_bytes()
    all_candidates = json.loads(selection_bytes)['cases']
    expected_count = len(all_candidates) if NUM_SAMPLES is None else NUM_SAMPLES
    assert 1 <= expected_count <= len(all_candidates)
    expected_candidates = all_candidates[:expected_count]
    ledger = json.loads(ledger_bytes)
    sources = {r["uri"]: r for r in ledger["sources"]}

    def source(uri):
        key = uri.removeprefix("s3://__OMNI_TV2V_BUCKET__/")
        data = (CACHE / (sha(key.encode()) + ".bin")).read_bytes()
        assert sha(data) == sources[uri]["sha256"] and len(data) == sources[uri]["bytes"]
        return data

    results = []
    for directory in sorted(BASE.glob("Task_530_*")):
        validate_sample_directory(directory, expected_commit=EXPECTED_COMMIT)
        canonical = json.loads((directory / "metadata.json").read_text())
        opt = canonical["optional"]
        assert sha(selection_bytes) == opt['selection_sha256']
        assert opt['candidate'] == expected_candidates[len(results)], 'Unexpected first-N candidate ordering'
        meta = dict(opt["case"], source_ledger_sha256=opt["source_ledger_sha256"],
                    prompt=opt["prompt"], generated_video_sha256=opt["payload_sha256"],
                    reference_image_sha256=canonical["reference"]["assets"][0]["sha256"])
        assert meta["source_ledger_sha256"] == sha(ledger_bytes)
        assert (directory / "prompt.txt").read_text().strip() == meta["prompt"]
        assert canonical["task"]["modality"] == "rv2v" and opt["reference_input_frame_index"] == 0
        target_unchanged = None
        previous_case = opt["candidate"].get("previous_preview_case")
        if PREVIEW and previous_case:
            previous = PREVIEW / previous_case
            for current, old in [("input_video.mp4","input_video.mp4"),("target_video.mp4","target_video.mp4"),
                                 ("prompt.txt","prompt.txt"),("reference/query.png","reference_image.png")]:
                assert sha((directory/current).read_bytes()) == sha((previous/old).read_bytes()), "Accepted preview payload changed"
            target_unchanged = True
        seq, query = meta["sequence"], meta["mother_id"]
        rows = {}
        for line in source(ROOT + f"{seq}_GT/TRA/man_track.txt").decode("utf-8-sig").splitlines():
            if line.strip():
                i, b, e, p = map(int, line.split())
                assert i not in rows
                rows[i] = b, e, p
        all_raw, labels = [], []
        for t in range(meta["source_start"], meta["source_end"] + 1):
            all_raw.append(cv2.imdecode(np.frombuffer(source(ROOT + f"{seq}/t{t:03d}.tif"), dtype=np.uint8), -1))
            labels.append(cv2.imdecode(np.frombuffer(source(ROOT + f"{seq}_GT/TRA/man_track{t:03d}.tif"), dtype=np.uint8), -1))
        assert len(all_raw) == meta["frame_count"]
        contrast = np.percentile(np.stack(all_raw), [.5, 99.5])
        assert np.array_equal(contrast, meta["contrast_low_high"])
        assert len({sha(f.tobytes()) for f in all_raw}) == len(all_raw), "Duplicated original frames"
        expected_centers = []
        transitions, previous = [], None
        for j, (raw, lab, rec) in enumerate(zip(all_raw, labels, meta["frames"], strict=True)):
            t = meta["source_start"] + j
            assert rec["source_frame"] == t and raw.shape == lab.shape == (700, 1100)
            actual_ids = set(map(int, np.unique(lab))) - {0}
            visible_ids = {i for i, (b, e, _) in rows.items() if b <= t <= e}
            assert actual_ids == visible_ids
            active = sorted(i for i in actual_ids if ancestry_matches(i, query, rows))
            assert active == rec["active_ids"] and len(active) == len(rec["marks"])
            assert j != 0 or active == [query]
            if previous != active:
                transitions.append({"source_frame": t, "ids": active})
            previous = active
            positions = []
            for track, recorded in zip(active, rec["marks"], strict=True):
                assert track == recorded["track_id"]
                binary = np.uint8(lab == track)
                components = cv2.connectedComponents(binary, connectivity=8)[0] - 1
                assert components == 1, "Disconnected official marker; inspect before accepting"
                m = cv2.moments(binary, binaryImage=True)
                x, y = m["m10"] / m["m00"], m["m01"] / m["m00"]
                assert abs(x - recorded["x"]) < 1e-9 and abs(y - recorded["y"]) < 1e-9
                assert int(lab[round(y), round(x)]) == track, "Centroid outside its official TRA marker"
                positions.append((round(x), round(y)))
            expected_centers.append(positions)
        # Reconstruct the reference independently from source TIFF and official GT.
        assert len(expected_centers[0]) == 1
        first_gray = np.uint8(np.clip((all_raw[0].astype(np.float32) - contrast[0]) * 255 / (contrast[1] - contrast[0]), 0, 255))
        expected_reference = cv2.cvtColor(first_gray, cv2.COLOR_GRAY2BGR)
        cv2.circle(expected_reference, expected_centers[0][0], 14, (255, 255, 0), 2, cv2.LINE_AA)
        reference_bytes = (directory / "reference/query.png").read_bytes()
        assert reference_bytes.startswith(bytes([137, 80, 78, 71, 13, 10, 26, 10]))
        assert sha(reference_bytes) == meta["reference_image_sha256"]
        actual_reference = cv2.imdecode(np.frombuffer(reference_bytes, np.uint8), cv2.IMREAD_COLOR)
        assert np.array_equal(actual_reference, expected_reference), "Reference contains wrong frame, style, crop, or future labels"
        metrics = {}
        for name in ["input_video.mp4", "target_video.mp4"]:
            path = directory / name
            assert sha(path.read_bytes()) == meta["generated_video_sha256"][name]
            probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_frames", "-of", "json", str(path)]))
            assert len(probe["streams"]) == 1
            stream = probe["streams"][0]
            assert stream["codec_type"] == "video" and stream["codec_name"] == "h264"
            assert stream["width"] == 1100 and stream["height"] == 700 and stream["pix_fmt"] == "yuv420p"
            assert stream["r_frame_rate"] == "6/1" and int(stream["nb_frames"]) == len(all_raw)
            assert abs(float(stream["duration"]) - len(all_raw) / 6) < 1e-5
            assert len(probe["frames"]) == len(all_raw)
            for j, f in enumerate(probe["frames"]):
                assert abs(float(f["best_effort_timestamp_time"]) - j / 6) < 1e-5
            cap = cv2.VideoCapture(str(path))
            errors, cyan_outside, minimum_circle_pixels = [], [], []
            for j, raw in enumerate(all_raw):
                ok, frame = cap.read()
                assert ok and frame.shape == (700, 1100, 3)
                gray = np.uint8(np.clip((raw.astype(np.float32) - contrast[0]) * 255 / (contrast[1] - contrast[0]), 0, 255))
                reference = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                centers = expected_centers[j] if name.startswith("target") else []
                allowed = np.zeros(raw.shape, np.uint8)
                for x, y in centers:
                    cv2.circle(reference, (x, y), 14, (255, 255, 0), 2, cv2.LINE_AA)
                    cv2.circle(allowed, (x, y), 19, 1, -1)
                delta = np.abs(frame.astype(np.int16) - reference.astype(np.int16))
                mae = float(delta.mean())
                assert mae < 3.0, f"Wrong visual source/order/overlay: {path.name} frame={j} mae={mae}"
                # Compression can blur outlines. Colored pixels may not occur elsewhere.
                b, g, r = [frame[:, :, k].astype(np.int16) for k in range(3)]
                cyan = (b - r > 35) & (g - r > 35)
                outside = int(np.count_nonzero(cyan & (allowed == 0)))
                assert outside == 0, "Extraneous cue/marker color outside expected locations"
                for x, y in centers:
                    yy, xx = np.ogrid[:700, :1100]
                    local = (xx-x)**2 + (yy-y)**2 <= 19**2
                    count = int(np.count_nonzero(cyan & local))
                    assert count > 100, "Missing/illegible expected cyan outline"
                    minimum_circle_pixels.append(count)
                if not centers:
                    assert not np.any(cyan), "Input leaks query/target marker on a frame (including frame zero)"
                errors.append(mae)
                cyan_outside.append(outside)
            assert cap.read()[0] is False
            cap.release()
            metrics[name] = {"decoded_frames": len(errors), "max_mean_absolute_rendering_error": max(errors),
                             "extraneous_cyan_pixels": sum(cyan_outside),
                             "minimum_cyan_pixels_per_expected_circle": min(minimum_circle_pixels) if minimum_circle_pixels else None}
        results.append({"case_id": directory.name, "frame_count": len(all_raw), "transitions": transitions,
                        "status": "PASS_TECHNICAL_CHECKS_ONLY", "media_checks": metrics,
                        "reference_checks": {"exact_official_first_frame_plus_single_query_circle": True,
                                             "shape_hw": [700, 1100], "format": "PNG", "no_future_labels": True},
                        "all_payloads_match_accepted_preview_when_applicable": target_unchanged, "input_first_frame_retained_and_unmarked": True})
        print(f"VERIFIED {directory.name} frames={len(all_raw)} transitions={transitions}", flush=True)
    assert len(results) == expected_count
    by_ordinal = {int(p.name.rsplit("_",1)[1]):p for p in BASE.glob("Task_530_*")}
    for i,j in [(1,5),(3,8)]:
        if CATALOG != 'validation' or not {i,j} <= set(by_ordinal):
            continue
        assert sha((by_ordinal[i]/"input_video.mp4").read_bytes()) == sha((by_ordinal[j]/"input_video.mp4").read_bytes())
        assert sha((by_ordinal[i]/"reference/query.png").read_bytes()) != sha((by_ordinal[j]/"reference/query.png").read_bytes())
        assert sha((by_ordinal[i]/"target_video.mp4").read_bytes()) != sha((by_ordinal[j]/"target_video.mp4").read_bytes())
    report = {"status": "PASS_TECHNICAL_CHECKS_ONLY", "human_pass": False, "formal_validation_samples": 0,
              "modality": "rv2v", "reference_images_checked": len(results), "case_count": len(results), "paired_frames_checked": sum(c["frame_count"] for c in results),
              "source_ledger_sha256": sha(ledger_bytes), "verifier_sha256": sha(Path(__file__).read_bytes()),
              "oracle_unit_tests": 3, "catalog": CATALOG, "cases": results,
              "limitations": ["Technical source/lineage/rendering checks do not replace human task review.",
                              "Local candidates only, at most two source sequences; not published Gate Validation or authorized Full.",
                              "TRA markers locate cells; circles do not reproduce biological segmentation contours."]}
    with REPORT.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--accepted-preview", type=Path)
    parser.add_argument('--catalog', choices=('validation','hela-census'), default='validation')
    parser.add_argument('--num-samples', type=int)
    args = parser.parse_args()
    BASE, CACHE, REPORT, PREVIEW, EXPECTED_COMMIT = args.samples, args.source_cache, args.report, args.accepted_preview, args.expected_commit
    CATALOG, NUM_SAMPLES = args.catalog, args.num_samples
    verify()
