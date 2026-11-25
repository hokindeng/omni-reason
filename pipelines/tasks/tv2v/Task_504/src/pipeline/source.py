"""Version-bound Raw selection and strict per-frame content validation."""
import hashlib
from collections import OrderedDict
import json
import re
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import cv2
import numpy as np

from .config import CONFIG

RAW_PREFIX = "raw/taxonomy/Task_504_accident_driver_attention_prediction_data-pipeline/"
MODALITIES = ("images", "fixation", "maps")

def sha256(data):
    return hashlib.sha256(data).hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()

def source_identity(candidate):
    return sha256(canonical([{"frame": f["number"], **{
        m: {"sha256": f[m]["sha256"], "bytes": f[m]["bytes"]}
        for m in MODALITIES}} for f in candidate["frames"]]))

def load_selection(path, expected_sha256, version_id=None):
    uri = urlparse(str(path))
    if uri.scheme == "s3":
        if uri.netloc != "__OMNI_TV2V_BUCKET__" or not uri.path.lstrip("/").startswith(RAW_PREFIX):
            raise ValueError("selection outside Task Raw namespace")
        if not version_id or version_id == "null":
            raise ValueError("S3 selection requires an immutable VersionId")
        import boto3
        response = boto3.client("s3").get_object(
            Bucket=uri.netloc, Key=uri.path.lstrip("/"), VersionId=version_id)
        if response.get("VersionId") != version_id or response["ContentLength"] > 1024 ** 3:
            response["Body"].close()
            raise ValueError("unexpected selection version or excessive manifest size")
        with response["Body"] as stream:
            payload = stream.read(response["ContentLength"] + 1)
        if len(payload) != response["ContentLength"]:
            raise ValueError("truncated source selection")
    elif uri.scheme:
        raise ValueError("selection must be a local file or versioned Task Raw S3 URI")
    else:
        payload = Path(path).read_bytes()
    if sha256(payload) != expected_sha256:
        raise ValueError("selection manifest digest mismatch")
    data = json.loads(payload)
    if data.get("schema") not in ("task504-source-selection/1", "task504-source-selection/2"):
        raise ValueError("unsupported source selection")
    candidates = data["candidates"]
    if not candidates:
        raise ValueError("empty source selection")
    if data.get("schema") == "task504-source-selection/2":
        if (data.get("partition_policy") != "train-only-v1"
                or any(c["split"] != "train" for c in candidates)):
            raise ValueError("qualified sources must follow frozen train-only policy")
    seen = set()
    groups = {}
    for c in candidates:
        if c["key"] in seen:
            raise ValueError("duplicate candidate identity")
        seen.add(c["key"])
        if c["split"] not in ("train", "validation", "test"):
            raise ValueError("invalid split")
        if not re.fullmatch(r"[1-9][0-9]*/[0-9]{3}", c["clip"]):
            raise ValueError("invalid source clip identity")
        if not isinstance(c["collision"], bool):
            raise ValueError("collision flag must be boolean")
        group = c["source_group"]
        if not isinstance(group, str) or not group.strip():
            raise ValueError("missing source group")
        if group in groups and groups[group] != c["split"]:
            raise ValueError("source group crosses splits")
        groups[group] = c["split"]
        start, end = c["window"]
        if type(start) is not int or type(end) is not int or start < 1 or end < start:
            raise ValueError("invalid inclusive one-based source window")
        if [f["number"] for f in c["frames"]] != list(range(start, end + 1)):
            raise ValueError("missing, reordered or extra frame")
        abnormal_start, abnormal_end = c["abnormal_window"]
        impact = c["impact_frame"]
        if any(type(v) is not int for v in (abnormal_start, abnormal_end, impact, c["source_num_frames"])):
            raise ValueError("annotation frame values must be integers")
        if not 1 <= abnormal_start <= abnormal_end <= c["source_num_frames"]:
            raise ValueError("invalid source annotation boundaries")
        if c["collision"] and not abnormal_start <= impact <= abnormal_end:
            raise ValueError("invalid impact boundary")
        if not c["collision"] and impact != -1:
            raise ValueError("invalid no-collision label")
        if c["kind"] == "hazard":
            if (start != max(1, abnormal_start - CONFIG.pre_abnormal_frames) or end != abnormal_end):
                raise ValueError("hazard window does not match three-second anchor")
        elif c["kind"] in ("normal_candidate", "normal"):
            if c["kind"] == "normal" and data.get("machine_source_review_complete") is not True:
                raise ValueError("normal label requires completed Owner Agent source review")
            if start != 1 or end - start + 1 != CONFIG.pre_abnormal_frames or end > abnormal_start - CONFIG.pre_abnormal_frames - CONFIG.normal_gap_before_hazard_frames - 1:
                raise ValueError("normal candidate overlaps hazard guard interval or hazard pre-context")
        else:
            raise ValueError("unknown window kind")
        expected_key = f"{int(c['clip'].split('/')[0]):03d}/{c['clip'].split('/')[1]}/{c['kind']}/{start:06d}-{end:06d}"
        if c["key"] != expected_key:
            raise ValueError("candidate key does not match its source window")
        source_uri = urlparse(c["source_uri"])
        if source_uri.scheme != "s3" or source_uri.netloc != "__OMNI_TV2V_BUCKET__" or not source_uri.path.lstrip("/").startswith(RAW_PREFIX) or not source_uri.path.endswith("/DADA2000/" + c["clip"] + "/"):
            raise ValueError("invalid source clip URI")
        if end > c["source_num_frames"]:
            raise ValueError("window exceeds source")
        for frame in c["frames"]:
            if type(frame["number"]) is not int:
                raise ValueError("frame ID must be an integer")
            for modality in MODALITIES:
                item = frame[modality]
                rel = PurePosixPath(item["path"])
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError("unsafe source path")
                expected = f"DADA2000/{c['clip']}/{modality}/{frame['number']:04d}.png"
                if not item["path"].endswith("/" + expected):
                    raise ValueError("source frame/modality identity mismatch")
                uri = urlparse(item["s3_uri"])
                if uri.scheme != "s3" or uri.netloc != "__OMNI_TV2V_BUCKET__" or not uri.path.lstrip("/").startswith(RAW_PREFIX):
                    raise ValueError("source outside Task Raw namespace")
                if item["s3_uri"] != c["source_uri"] + modality + f"/{frame['number']:04d}.png":
                    raise ValueError("source clip and frame URI mismatch")
                if not uri.path.endswith("/" + item["path"]):
                    raise ValueError("S3/local source identity mismatch")
                if not item["version_id"] or item["version_id"] == "null":
                    raise ValueError("unversioned source")
                if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) or type(item["bytes"]) is not int or item["bytes"] <= 0:
                    raise ValueError("invalid source identity")
        if c["source_payload_digest"] != source_identity(c):
            raise ValueError("candidate payload digest mismatch")
    keys = [c["key"] for c in candidates]
    if keys != sorted(keys):
        raise ValueError("candidate order must be sorted logical keys")
    return data

class SourceReader:
    def __init__(self, local_root=None):
        self.root = Path(local_root).resolve() if local_root else None
        self.s3 = None
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.cache_limit = 128 * 1024 * 1024

    def read(self, record):
        if self.root:
            path = (self.root / record["path"]).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError("source path escapes root")
            payload = path.read_bytes()
        else:
            cache_key = (record["s3_uri"], record["version_id"], record["sha256"], record["bytes"])
            if cache_key in self.cache:
                self.cache.move_to_end(cache_key)
                return self.cache[cache_key]
            if self.s3 is None:
                import boto3
                self.s3 = boto3.client("s3")
            uri = urlparse(record["s3_uri"])
            response = self.s3.get_object(Bucket=uri.netloc, Key=uri.path.lstrip("/"),
                                          VersionId=record["version_id"])
            if (response.get("VersionId") != record["version_id"]
                    or response["ContentLength"] != record["bytes"]):
                response["Body"].close()
                raise ValueError("Raw response version/size mismatch")
            with response["Body"] as stream:
                payload = stream.read(record["bytes"] + 1)
        if len(payload) != record["bytes"] or sha256(payload) != record["sha256"]:
            raise ValueError("Raw size/SHA-256 mismatch")
        if self.root is None and len(payload) <= self.cache_limit:
            while self.cache and self.cache_bytes + len(payload) > self.cache_limit:
                _, removed = self.cache.popitem(last=False)
                self.cache_bytes -= len(removed)
            self.cache[cache_key] = payload
            self.cache_bytes += len(payload)
        return payload

    def frame(self, record, width, height):
        arrays = {}
        for name in MODALITIES:
            # RGB source filenames can end in .png while containing JPEG bytes.
            flag = cv2.IMREAD_COLOR if name == "images" else cv2.IMREAD_UNCHANGED
            array = cv2.imdecode(np.frombuffer(self.read(record[name]), np.uint8), flag)
            shape = (height, width, 3) if name == "images" else (height, width)
            if array is None or array.shape != shape or array.dtype != np.uint8:
                raise ValueError(f"source decode/shape/type mismatch: {name}")
            arrays[name] = array
        fixation = arrays["fixation"]
        if not np.isin(fixation, (0, 1)).all() or not np.any(fixation):
            raise ValueError("invalid or missing recorded fixation")
        if arrays["maps"].max() == 0:
            raise ValueError("missing attention map")
        return arrays["images"], arrays["maps"]
