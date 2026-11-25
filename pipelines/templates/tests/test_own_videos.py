"""Offline acceptance of the own-video tutorial using explicitly generated test inputs.

Run from the checkout: python3 pipelines/templates/tests/test_own_videos.py --output PATH
All inputs, mutated negative fixtures, exports and evidence are retained at PATH.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "toolkit"))
from omni_data import core, media


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    commands = []

    def run(name, args, expected=0):
        result = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT,
                                capture_output=True, text=True, timeout=600)
        (output / (name + ".log")).write_text(result.stdout + "\n" + result.stderr)
        commands.append({"name": name, "returncode": result.returncode, "expected": expected})
        write_json(output / "progress.json", {"commands": commands})
        if result.returncode != expected:
            raise AssertionError((name, result.returncode, result.stdout[-800:], result.stderr[-1200:]))
        return json.loads(result.stdout) if result.returncode == 0 else None

    fixture = output / "inputs"
    fixture.mkdir()
    width, height, fps, frame_count = 96, 64, 6, 9
    for index in range(1, 21):
        frames = []
        for frame_id in range(frame_count):
            # Independent input fixture, not the task's target-generation implementation.
            frame = bytearray(bytes((25 + 18 * frame_id, 45 + index * 6, 170 - frame_id * 12)) * (width * height))
            for y in range(12 + index, 38 + index):
                for x in range(6 + frame_id * 7, 22 + frame_id * 7):
                    offset = (y * width + x) * 3
                    frame[offset:offset + 3] = bytes((220, 215 - index * 5, 35))
            frames.append(bytes(frame))
        path = fixture / f"clip-{index:03d}.mp4"
        path.write_bytes(media.encode_video(frames, width, height, fps))
        decoded = media.decode(path, width, height)
        for endpoint, frame in [("first", decoded[0]), ("last", decoded[-1])]:
            (fixture / f"clip-{index:03d}-{endpoint}.png").write_bytes(media.png(frame, width, height))

    checks = {}
    task_path = ROOT / "pipelines/templates/own-video-task.py"
    spec = importlib.util.spec_from_file_location("own_video_test_task", task_path)
    task = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task)

    for modality in ["tv2v", "rv2v"]:
        workspace = output / modality
        (workspace / "clips").mkdir(parents=True)
        if modality == "rv2v":
            (workspace / "references").mkdir()
        for index in range(1, 21):
            shutil.copy2(fixture / f"clip-{index:03d}.mp4", workspace / "clips" / f"clip-{index:03d}.mp4")
            if modality == "rv2v":
                endpoint = "first" if index % 2 else "last"
                shutil.copy2(fixture / f"clip-{index:03d}-{endpoint}.png",
                             workspace / "references" / f"clip-{index:03d}.png")
        preparation = run(modality + "-prepare", [
            "pipelines/templates/prepare-own-videos.py", "--workspace", workspace,
            "--modality", modality, "--dataset", "self-generated-acceptance-clips",
            "--origin", "Independent procedural test fixture; no external footage."
        ])
        assert preparation["declared_records"] == 20 and preparation["initial_count"] == 5
        cfgpath = workspace / "config.json"
        cfg = json.loads(cfgpath.read_text())
        before_plan = {p.relative_to(workspace).as_posix(): digest(p)
                       for p in workspace.rglob("*") if p.is_file()}
        planned = run(modality + "-plan", ["toolkit/run.py", "plan", cfgpath])
        assert planned["source_records"] == 20 and planned["count"] == 5
        assert not (workspace / "data").exists()
        assert before_plan == {p.relative_to(workspace).as_posix(): digest(p)
                               for p in workspace.rglob("*") if p.is_file()}
        generated = run(modality + "-five", ["toolkit/run.py", "run", cfgpath])
        assert generated["created"] == 5 and generated["semantic"] == "PASS"
        run(modality + "-validate", ["toolkit/run.py", "run", cfgpath, "--validate-only"])
        run(modality + "-read", ["toolkit/run.py", "read-sample", workspace / "data", "--first"])
        run(modality + "-preview", ["toolkit/run.py", "preview", workspace / "data", "--output", workspace / "preview"])
        original = {p.relative_to(workspace / "data").as_posix(): digest(p)
                    for p in (workspace / "data/samples").rglob("*") if p.is_file()}
        cfg["count"] = 20
        write_json(cfgpath, cfg)
        extended = run(modality + "-extend", ["toolkit/run.py", "run", cfgpath])
        assert extended["created"] == 15 and extended["skipped"] == 5
        assert all(digest(workspace / "data" / rel) == value for rel, value in original.items())
        reused = run(modality + "-reuse", ["toolkit/run.py", "run", cfgpath])
        assert reused["skipped"] == 20
        definition, samples = core.samples(workspace / "data")
        sample_path, md = samples[0]
        assert md["source"]["sample_id"] == "clip-001"
        assert md["source"]["dataset"] == "self-generated-acceptance-clips"
        held = workspace / "retained-missing-target.mp4"
        (sample_path / "target_video.mp4").rename(held)
        recovered = run(modality + "-recover", ["toolkit/run.py", "run", cfgpath, "--resume-incomplete"])
        assert recovered["recovered"] == 1
        assert digest(held) == digest(sample_path / "target_video.mp4")

        wrong = workspace / "wrong-order"
        shutil.copytree(sample_path, wrong)
        if modality == "tv2v":
            (wrong / "target_video.mp4").write_bytes((wrong / "input_video.mp4").read_bytes())
        else:
            (wrong / "reference/start.png").write_bytes((fixture / "clip-001-last.png").read_bytes())
        failures = task.check_semantics(wrong, md)
        assert failures, "semantic checker accepted wrong order/reference"
        write_json(workspace / "negative-semantic.json", {"failures": failures})

        run(modality + "-export", ["toolkit/run.py", "export", workspace / "data", "--format", "tar",
                                  "--output", workspace / "data.tar"])
        run(modality + "-extract", ["tools/extract_release.py", workspace / "data.tar",
                                   "--output", workspace / "readback"])
        readback_cfg = dict(cfg, output="readback")
        readback_config = workspace / "readback-config.json"
        write_json(readback_config, readback_cfg)
        run(modality + "-readback-semantic", ["toolkit/run.py", "run", readback_config, "--validate-only"])
        run(modality + "-readback-first", ["toolkit/run.py", "read-sample", workspace / "readback", "--first"])
        assert {p.relative_to(workspace / "data").as_posix(): digest(p)
                for p in (workspace / "data").rglob("*") if p.is_file()} == {
                p.relative_to(workspace / "readback").as_posix(): digest(p)
                for p in (workspace / "readback").rglob("*") if p.is_file()}
        checks[modality] = {"samples": 20, "initial_five_preserved": True,
                            "semantic_negative_rejected": True, "missing_file_recovery": True,
                            "export_readback_same_bytes": True}

    rv = output / "rv2v"
    manifest = json.loads((rv / "inputs.json").read_text())
    flipped = json.loads(json.dumps(manifest))
    flipped["records"] = [flipped["records"][0]]
    flipped["records"][0]["reference"] = "references/opposite.png"
    shutil.copy2(fixture / "clip-001-last.png", rv / "references/opposite.png")
    write_json(rv / "opposite-inputs.json", flipped)
    cfg = json.loads((rv / "config.json").read_text())
    cfg.update(output="opposite-data", count=1, input_manifest="opposite-inputs.json")
    write_json(rv / "opposite-config.json", cfg)
    run("rv2v-opposite-reference", ["toolkit/run.py", "run", rv / "opposite-config.json"])
    _, baseline = core.samples(rv / "data")
    _, opposite = core.samples(rv / "opposite-data")
    assert baseline[0][1]["optional"]["semantic_facts"]["direction"] == "forward"
    assert opposite[0][1]["optional"]["semantic_facts"]["direction"] == "reverse"
    assert digest(baseline[0][0] / "input_video.mp4") == digest(opposite[0][0] / "input_video.mp4")
    assert digest(baseline[0][0] / "target_video.mp4") != digest(opposite[0][0] / "target_video.mp4")
    checks["reference_changes_answer"] = True

    # Changing a declared source must not be accepted as an extension.
    tv = output / "tv2v"
    source = tv / "clips/clip-006.mp4"
    with source.open("ab") as handle:
        handle.write(b"changed-source-test")
    run("changed-input-rejected", ["toolkit/run.py", "run", tv / "config.json"], expected=2)
    source.write_bytes((fixture / "clip-006.mp4").read_bytes())
    assert digest(source) == digest(fixture / "clip-006.mp4")
    checks["changed_input_rejected"] = True
    result = {"status": "PASS", "checks": checks, "commands": commands,
              "input_kind": "self-generated acceptance fixture, not external user footage",
              "human_review": "NOT_RECORDED", "output": str(output)}
    write_json(output / "result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
