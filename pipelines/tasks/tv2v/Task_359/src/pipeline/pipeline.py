from __future__ import annotations
import hashlib, json, re, shutil, subprocess
from pathlib import Path
from typing import Iterable
from core.base import TASK_ID, TASK_NAME, canonical, fingerprint, probe, validate_metadata

class JavEditPipeline:
    def __init__(self, metadata_path: Path, source_root: Path, output_root: Path, commit: str):
        self.metadata_path, self.source_root, self.output_root, self.commit = metadata_path, source_root, output_root, commit
        with metadata_path.open(encoding="utf-8") as handle:
            self.rows = json.load(handle)
        required = {"ordinal", "category", "sample", "prompt", "source", "target", "motion_score"}
        if not self.rows or any(set(r) != required for r in self.rows):
            raise ValueError("manifest schema invalid")
        names = [r["sample"] for r in self.rows]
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
            category = self.visual_category(row["category"])
            if self.audio_dependent_prompt(row["prompt"]):
                raise ValueError(f"audio-dependent prompt excluded at manifest ordinal {ordinal}")
            name = row["sample"]
            source, target = self.source_root / "source" / row["source"], self.source_root / "edited" / row["target"]
            if not source.is_file() or not target.is_file():
                raise FileNotFoundError(f"missing paired media for CSV ordinal {ordinal}: {name}")
            sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
            out = self.output_root / sample_id
            optional = {"manifest_ordinal": ordinal, "category": category, "source_category": row["category"], "source_member": row["source"], "target_member": row["target"], "motion_score": row["motion_score"], "instruction_sha256": hashlib.sha256(row["prompt"].encode()).hexdigest(), "dataset_revision": "218fa3a1112f90ae5ac33fdc966c3255f5b83976", "source_repo": "Coraxor/JAVEdit-100k", "audio_policy": "excluded; visual-only task"}
            meta = {"schema_version": "1.2", "sample_id": sample_id,
                    "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                    "source": {"dataset": "Coraxor/JAVEdit-100k", "split": "train-preview", "sample_id": name,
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
            for src, dst in ((source, out / "input_video.mp4"), (target, out / "target_video.mp4")):
                streams = json.loads(subprocess.run([
                    "ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
                    "-of", "json", str(src),
                ], check=True, capture_output=True, text=True).stdout).get("streams", [])
                if any(stream.get("codec_type") == "audio" for stream in streams):
                    subprocess.run([
                        "ffmpeg", "-v", "error", "-y", "-i", str(src),
                        "-map", "0:v:0", "-c:v", "copy", "-an", "-movflags", "+faststart", str(dst),
                    ], check=True)
                else:
                    shutil.copyfile(src, dst)
            (out / "prompt.txt").write_bytes(row["prompt"].encode("utf-8"))
            (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            results.append({"sample_id": sample_id, "status": "generated"})
        return {"task": {"id": TASK_ID, "name": TASK_NAME}, "candidate_count": len(results), "samples": results}

    @staticmethod
    def visual_category(source_category: str) -> str:
        mapping = {
            "background": "background_replacement",
            "person": "subject_attribute_editing",
            "remove": "subject_removal",
        }
        if source_category not in mapping:
            raise ValueError(f"unsupported/audio-dependent category excluded: {source_category!r}")
        return mapping[source_category]

    @staticmethod
    def audio_dependent_prompt(prompt: str) -> bool:
        markers = (
            r"\baudio\b", r"\bvoice\b", r"\bvocal", r"\bspeech\b", r"\bspoken\b",
            r"\bdialogue\b", r"\blip[- ]?sync\b", r"\bmusic\b", r"\bsoundtrack\b",
            r"\bambient sound", r"\bbackground noise", r"\bsinging\b",
        )
        return any(re.search(marker, prompt, flags=re.IGNORECASE) for marker in markers)
