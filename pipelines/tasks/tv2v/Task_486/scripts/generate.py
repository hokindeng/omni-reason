import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.pipeline import generate


def main():
    p = argparse.ArgumentParser(
        description="Generate exact four-file Task 486 samples from immutable retained Raw."
    )
    p.add_argument("--repository", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--raw-publication", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scope", choices=["validation", "full"], default="validation")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--num-samples", type=int)
    group.add_argument("--sample-ids", nargs="+")
    args = p.parse_args()
    result = generate(
        args.repository,
        args.manifest,
        args.source_root,
        args.output,
        args.raw_publication,
        args.num_samples,
        args.sample_ids,
        args.scope,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
