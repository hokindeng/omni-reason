import argparse
import base64
import concurrent.futures
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(
    description="Acquire generation-pinned official AITW shards"
)
parser.add_argument("--inventory", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--receipt", required=True, type=Path)
args = parser.parse_args()
inventory = json.loads(args.inventory.read_text())
out = args.output
out.mkdir(parents=True, exist_ok=True)
gsutil = shutil.which("gsutil")
if gsutil is None:
    raise RuntimeError("gsutil must be installed in the activated environment")


def acquire(item):
    name = item["name"]
    dst = out / name.split("/")[1] / name.split("/")[-1]
    dst.parent.mkdir(exist_ok=True)
    if not dst.exists():
        partial = dst.with_name(dst.name + ".partial")
        if partial.exists():
            raise FileExistsError("partial source exists; inspect before retry")
        subprocess.run(
            [
                gsutil,
                "-q",
                "cp",
                "gs://gresearch/" + name + "#" + item["generation"],
                str(partial),
            ],
            check=True,
        )
        validate(partial, item)
        partial.rename(dst)
    facts = validate(dst, item)
    receipt = dst.with_name(dst.name + ".receipt.json")
    record = dict(source_name=name, generation=item["generation"], **facts)
    data = json.dumps(record, sort_keys=True, indent=2) + "\n"
    if receipt.exists():
        if receipt.read_text() != data:
            raise RuntimeError("receipt mismatch")
    else:
        receipt.write_text(data)
    print(json.dumps(record), flush=True)
    return record


def validate(p, item):
    h = hashlib.sha256()
    md = hashlib.md5()
    size = 0
    with p.open("rb") as f:
        while chunk := f.read(8 * 1024**2):
            h.update(chunk)
            md.update(chunk)
            size += len(chunk)
    if (
        size != int(item["size"])
        or base64.b64encode(md.digest()).decode() != item["md5Hash"]
    ):
        raise RuntimeError("source integrity mismatch " + p.name)
    return {"bytes": size, "sha256": h.hexdigest(), "md5_verified": True}


with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    records = list(pool.map(acquire, inventory))
p = args.receipt
data = json.dumps(records, sort_keys=True, indent=2) + "\n"
if p.exists() and p.read_text() != data:
    raise RuntimeError("inventory receipt mismatch")
if not p.exists():
    p.write_text(data)
print("DOWNLOAD_COMPLETE", len(records), sum(r["bytes"] for r in records), flush=True)
