"""Read exact-version ZIP metadata and all small prompt members, never write S3."""

import concurrent.futures
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import boto3
from botocore.config import Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.remote_zip import S3RangeReader

BUCKET = "__OMNI_TV2V_BUCKET__"
KEY = "raw/taxonomy/RefVideo6M/revision_156c2cff5e537a788f1c6aaccfe08235093aec66/videos/501.zip"


def main():
    client = boto3.Session(region_name="us-east-2").client(
        "s3", config=Config(max_pool_connections=20)
    )
    from src.pipeline.config import VERSION_ID

    head = client.head_object(Bucket=BUCKET, Key=KEY, VersionId=VERSION_ID)
    archive = {
        "bucket": BUCKET,
        "key": KEY,
        "version_id": head["VersionId"],
        "size": head["ContentLength"],
    }
    with zipfile.ZipFile(S3RangeReader(client, **archive, read_ahead_bytes=16384)) as z:
        infos = z.infolist()
    names = {x.filename: x for x in infos}
    prompts = [x for x in infos if x.filename.endswith("_prompt.txt")]

    def inspect(pair):
        ordinal, info = pair
        r = S3RangeReader(client, **archive, read_ahead_bytes=2048)
        # Share only immutable directory metadata, never the seekable reader.
        r.seek(info.header_offset)
        import binascii
        import struct
        import zlib

        header = r.read(30)
        values = struct.unpack("<4s5H3I2H", header)
        if values[0] != b"PK\x03\x04":
            raise ValueError("bad local header")
        r.seek(info.header_offset + 30 + values[-2] + values[-1])
        data = r.read(info.compress_size)
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("unsupported compression")
        if len(data) != info.file_size or binascii.crc32(data) != info.CRC:
            raise ValueError("CRC/size mismatch")
        value = json.loads(data)
        instructions = value.get("instructions", [])
        vfx = any(
            isinstance(s, str) and s.startswith("VFX Editing:") for s in instructions
        )
        result = {
            "ordinal": ordinal,
            "prompt_member": info.filename,
            "prompt_sha256": hashlib.sha256(data).hexdigest(),
            "metadata": value,
            "is_vfx": vfx,
        }
        result["members"] = {}
        for role, field in [("input", "src_video_path"), ("target", "tgt_video_path")]:
            path = value.get(field)
            member = names.get(path)
            result["members"][role] = (
                None
                if member is None
                else {
                    "path": path,
                    "bytes": member.file_size,
                    "crc32": f"{member.CRC:08x}",
                    "header_offset": member.header_offset,
                    "compress_size": member.compress_size,
                    "compress_type": member.compress_type,
                }
            )
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        records = list(pool.map(inspect, enumerate(prompts)))
    vfx = [r for r in records if r["is_vfx"]]
    report = {
        "archive": archive,
        "archive_etag": head["ETag"].strip('"'),
        "prompt_count": len(records),
        "vfx_count": len(vfx),
        "vfx_records": vfx,
        "boundary_records": [
            r
            for r in records
            if any(abs(r["ordinal"] - v["ordinal"]) == 1 for v in vfx)
            and not r["is_vfx"]
        ],
        "missing_pairs": sum(
            any(m is None for m in r["members"].values()) for r in vfx
        ),
        "reference_conditioned": sum(
            any(
                r["metadata"].get(k)
                for k in ["img_ref_path", "img_bbox_path", "img_circle_path"]
            )
            for r in vfx
        ),
        "duplicate_source_ids": len(vfx)
        - len({r["metadata"].get("src_video_path") for r in vfx}),
        "all_prompts_sha256": hashlib.sha256(
            json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    import argparse
    import gzip

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = {
        "schema_version": "task447-source-inventory/1",
        "archive": report["archive"],
        "archive_etag": report["archive_etag"],
        "candidates": report["vfx_records"],
        "candidate_count": len(vfx),
        "source_prompt_count": len(records),
    }
    payload = gzip.compress(
        (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode(),
        mtime=0,
    )
    from src.pipeline.config import INVENTORY_SHA256

    if hashlib.sha256(payload).hexdigest() != INVENTORY_SHA256:
        raise ValueError("source reconstruction differs from frozen census")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        f.write(payload)
    print("PASS: exact frozen inventory reproduced")


if __name__ == "__main__":
    main()
