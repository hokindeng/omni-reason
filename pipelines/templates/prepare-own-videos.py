"""Bind local clips to the runnable own-video tutorial without copying media."""
from pathlib import Path
import argparse
import json


def prepare(workspace, modality, dataset, origin):
    workspace = Path(workspace).resolve()
    clips = workspace / "clips"
    if not clips.is_dir() or workspace.is_symlink() or clips.is_symlink():
        raise ValueError("Create a regular workspace/clips directory containing your MP4 files.")
    paths = sorted(clips.glob("*.mp4"))
    if len(paths) < 5:
        raise ValueError("Provide at least five MP4 clips; all available records are declared.")
    outputs = [workspace / name for name in ("task.py", "inputs.json", "config.json")]
    if any(path.exists() or path.is_symlink() for path in outputs):
        raise ValueError("task.py, inputs.json and config.json must be new files; keep the existing task intact.")
    rows = []
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Clip paths must be regular files.")
        row = {
            "id": path.stem, "input": path.relative_to(workspace).as_posix(),
            "source": {"dataset": dataset, "uri": "local://" + path.name, "asset_origin": origin},
        }
        if modality == "rv2v":
            ref = workspace / "references" / (path.stem + ".png")
            if ref.is_symlink() or ref.parent.is_symlink() or not ref.is_file():
                raise ValueError(f"Missing regular endpoint image: references/{path.stem}.png")
            row["reference"] = ref.relative_to(workspace).as_posix()
        rows.append(row)
    task_source = Path(__file__).with_name("own-video-task.py").read_bytes()
    content = {
        "task.py": task_source,
        "inputs.json": (json.dumps({"schema": "omni-user-inputs/1", "records": rows}, indent=2) + "\n").encode(),
        "config.json": (json.dumps({
            "schema": "omni-task-config/1", "task_file": "task.py", "output": "data",
            "count": 5, "seed": 0, "parameters": {"modality": modality}, "input_manifest": "inputs.json",
        }, indent=2) + "\n").encode(),
    }
    for name, raw in content.items():
        with (workspace / name).open("xb") as handle:
            handle.write(raw)
    return {"status": "PREPARED", "workspace": str(workspace), "declared_records": len(rows),
            "initial_count": 5, "media_copied": False, "next": "Review inputs.json, then plan and run config.json."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--modality", choices=["tv2v", "rv2v"], required=True)
    parser.add_argument("--dataset", required=True, help="Actual source collection name")
    parser.add_argument("--origin", required=True, help="Actual origin and permitted use of these clips/references")
    args = parser.parse_args()
    if not args.dataset.strip() or not args.origin.strip():
        parser.error("dataset and origin must be nonempty")
    try:
        print(json.dumps(prepare(args.workspace, args.modality, args.dataset, args.origin), indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(2, str(exc) + "\n")
