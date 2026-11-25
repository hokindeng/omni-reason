from __future__ import annotations
import csv, hashlib, json, shutil
from pathlib import Path
from typing import Iterable
from core.base import TASK_ID, TASK_NAME, canonical, fingerprint, probe, validate_metadata

class InsViEPipeline:
    def __init__(self, metadata_path: Path, source_root: Path, output_root: Path, commit: str):
        self.metadata_path, self.source_root, self.output_root, self.commit = metadata_path, source_root, output_root, commit
        with metadata_path.open(encoding="utf-8", newline="") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows or set(self.rows[0]) != {"video", "instruct"}:
            raise ValueError("alignment CSV must contain exactly video,instruct")
        if any(not r["video"].strip() or not r["instruct"].strip() for r in self.rows):
            raise ValueError("blank video or instruction")
        names = [r["video"] for r in self.rows]
        if len(names) != len(set(names)):
            raise ValueError("duplicate video rows in alignment CSV")

    def select(self, indices: tuple[int, ...] | None, num_samples: int | None):
        ordinals = list(indices) if indices is not None else list(range(1, (num_samples or len(self.rows)) + 1))
        if not ordinals or min(ordinals) < 1 or max(ordinals) > len(self.rows):
            raise ValueError("sample ordinal outside CSV")
        return [(n, self.rows[n - 1]) for n in ordinals]

    def generate(self, candidates: Iterable[tuple[int, dict[str, str]]]) -> dict:
        self.output_root.mkdir(parents=True, exist_ok=True)
        results = []
        for ordinal, row in candidates:
            name = row["video"]
            source, target = self.source_root / "source" / name, self.source_root / "edited" / name
            if not source.is_file() or not target.is_file():
                raise FileNotFoundError(f"missing paired media for CSV ordinal {ordinal}: {name}")
            sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
            out = self.output_root / sample_id
            optional = {"csv_ordinal": ordinal, "video_member": name,
                        "instruction_sha256": hashlib.sha256(row["instruct"].encode()).hexdigest(),
                        "dataset_revision": "12efa8dee73ec310f9ad42aee502ca4fad73bc30"}
            meta = {"schema_version": "1.2", "sample_id": sample_id,
                    "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                    "source": {"dataset": "wyh6666/InsViE", "split": "train", "sample_id": name,
                               "uri": f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{TASK_ID}_{TASK_NAME}_data-pipeline/source/{name}"},
                    "media": {"input": probe(source), "target": probe(target)},
                    "pipeline": {"name": TASK_NAME, "version": "0.1.0", "commit": self.commit},
                    "optional": optional, "identity": {"sample_fingerprint": ""}}
            meta["media"]["input"]["file"], meta["media"]["target"]["file"] = "input_video.mp4", "target_video.mp4"
            meta["identity"]["sample_fingerprint"] = fingerprint(meta)
            validate_metadata(meta, sample_id, self.commit)
            if out.exists():
                existing = json.loads((out / "metadata.json").read_text())
                validate_metadata(existing, sample_id, self.commit)
                if canonical(existing) != canonical(meta): raise FileExistsError(f"existing sample differs: {sample_id}")
                results.append({"sample_id": sample_id, "status": "skipped"}); continue
            out.mkdir()
            shutil.copyfile(source, out / "input_video.mp4")
            shutil.copyfile(target, out / "target_video.mp4")
            (out / "prompt.txt").write_text(row["instruct"].strip() + "\n", encoding="utf-8")
            (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            results.append({"sample_id": sample_id, "status": "generated"})
        return {"task": {"id": TASK_ID, "name": TASK_NAME}, "candidate_count": len(results), "samples": results}
