import hashlib, json

def compute_sample_fingerprint(metadata):
    logical = {"task": metadata["task"], "source": metadata["source"], "optional": metadata["optional"]}
    return hashlib.sha256(json.dumps(logical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def validate_metadata(metadata, sample_id=None, expected_commit=None):
    assert metadata["schema_version"] == "1.2"
    assert metadata["sample_id"] == sample_id
    assert metadata["task"]["modality"] == "v2v"
    assert metadata["pipeline"]["commit"] == expected_commit
    assert metadata["identity"]["sample_fingerprint"] == compute_sample_fingerprint(metadata)
