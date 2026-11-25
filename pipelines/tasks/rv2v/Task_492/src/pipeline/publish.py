"""Create-only publication of verified five-part payloads to fixed task namespaces."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import time
import uuid
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from core.base import validate_metadata, validate_sample_directory
from core.git import resolve_clean_commit
from .config import TASK_ROOT, TASK_ID, TASK_NAME, OUTPUT_BUCKET
from .pipeline import FILES
from .source import load_query_scope
from .util import identity, sha256, verify_file, write_json_new


def head(s3, key):
    try:
        return s3.head_object(Bucket=OUTPUT_BUCKET, Key=key)
    except ClientError as exc:
        if exc.response['Error']['Code'] in ('404', 'NoSuchKey', 'NotFound'):
            return None
        raise


def readback(s3, key, version, expected):
    if not isinstance(version, str) or not version or version == 'null':
        raise ValueError('publication requires a non-null S3 VersionId')
    response = s3.get_object(Bucket=OUTPUT_BUCKET, Key=key, VersionId=version)
    if response.get('VersionId') != version or response['ContentLength'] != expected['bytes']:
        raise ValueError('published exact-version identity mismatch')
    digest, size = hashlib.sha256(), 0
    with response['Body'] as body:
        for block in iter(lambda: body.read(1 << 20), b''):
            digest.update(block)
            size += len(block)
    if size != expected['bytes'] or digest.hexdigest() != expected['sha256']:
        raise ValueError('published exact-version body hash mismatch')
    return {'bucket': OUTPUT_BUCKET, 'key': key, 'version_id': version,
            'bytes': size, 'sha256': digest.hexdigest(), 'exact_version_readback': True}


def publish_file(s3, path, key, expected, metadata):
    verify_file(path, expected)
    existing = head(s3, key)
    if existing:
        if existing['ContentLength'] != expected['bytes'] or existing.get('Metadata') != metadata:
            raise ValueError('S3 collision: no overwrite or adoption of unknown provenance: ' + key)
        return {**readback(s3, key, existing.get('VersionId'), expected), 'action': 'reused_verified'}
    body = path.read_bytes()
    content_type = 'image/png' if path.suffix == '.png' else 'video/mp4' if path.suffix == '.mp4' else ('application/json' if path.suffix == '.json' else 'text/plain; charset=utf-8')
    try:
        response = s3.put_object(Bucket=OUTPUT_BUCKET, Key=key, Body=body, IfNoneMatch='*',
            ContentType=content_type, ServerSideEncryption='AES256', Metadata=metadata,
            ContentMD5=base64.b64encode(hashlib.md5(body).digest()).decode())
    except ClientError as exc:
        if exc.response['Error']['Code'] not in ('PreconditionFailed', '412', 'ConditionalRequestConflict'):
            raise
        # A concurrent creator is acceptable only after the same full identity
        # checks; no retry ever drops the create-only condition.
        existing = head(s3, key)
        if not existing or existing['ContentLength'] != expected['bytes'] or existing.get('Metadata') != metadata:
            raise ValueError('concurrent S3 collision: ' + key) from exc
        return {**readback(s3, key, existing.get('VersionId'), expected), 'action': 'reused_verified'}
    return {**readback(s3, key, response.get('VersionId'), expected), 'action': 'created'}



def validate_generation_source(generation, commit):
    frozen = json.loads((TASK_ROOT / 'source_bindings.json').read_text())
    scope, scope_digest = load_query_scope(frozen, TASK_ROOT / 'query_quality_scope.json')
    from .query_variants import load_variant_scope, canonical_variant_id
    variants, variant_digest = load_variant_scope(scope, scope_digest, TASK_ROOT / 'query_variant_scope.json')
    inventory_digest = identity({'raw': frozen, 'query_quality_scope': scope_digest, 'query_variant_scope': variant_digest})
    if (frozen.get('status') != 'FROZEN' or not generation['passed']
            or generation['producing_commit'] != commit
            or generation['source_inventory_digest'] != inventory_digest):
        raise ValueError('generation audit does not bind this clean code and frozen source')
    accepted_ids = {canonical_variant_id(row['sample_id'], v['variant_index'])
                    for row in variants['windows'] for v in row['decision']['variants']}
    if not set(generation['selected_sample_ids']).issubset(accepted_ids):
        raise ValueError('generation includes samples rejected by the quality scope')
    return frozen


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--payload', type=Path, required=True)
    p.add_argument('--generation-audit', type=Path, required=True)
    p.add_argument('--scope', choices=('validation', 'final'), required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--run-identity', type=Path, required=True)
    p.add_argument('--media-audit', type=Path)
    p.add_argument('--final-plan', type=Path)
    p.add_argument('--receipt-dir', type=Path, required=True)
    args = p.parse_args(argv)
    if not re.fullmatch('[0-9a-f]{64}', args.run_id):
        p.error('--run-id must be the sealed generation identity SHA-256')
    commit = resolve_clean_commit(TASK_ROOT.parents[2])
    generation = json.loads(args.generation_audit.read_text())
    frozen = validate_generation_source(generation, commit)
    if generation['failures'] or generation.get('source_failures'):
        raise ValueError('cannot publish a generation run with failures')
    recipe = json.loads(args.run_identity.read_text())
    expected_recipe = {
        'code_commit': commit, 'source_inventory_sha256': generation['source_inventory_digest'],
        'dependency_lock_sha256': sha256(TASK_ROOT / 'requirements.lock'), 'container_image_digest': None,
        'entrypoint': (TASK_ROOT.relative_to(TASK_ROOT.parents[2]) / 'scripts/generate.py').as_posix(),
        'arguments': generation['command'][1:],
        'config_sha256': identity({'render': generation['render_contract'], 'prompt_sha256': generation['prompt_sha256'], 'source_bindings': generation['source_bindings']}),
        'seed': None, 'order': generation['candidate_order'],
    }
    if set(recipe) != set(expected_recipe) | {'task_tree_sha256'} or any(recipe.get(k) != v for k, v in expected_recipe.items()) or identity(recipe) != args.run_id:
        raise ValueError('publication run ID is not the exact generation recipe identity')
    if not re.fullmatch('[0-9a-f]{64}', recipe['task_tree_sha256']):
        raise ValueError('generation recipe task tree digest is invalid')
    if args.receipt_dir.resolve() == TASK_ROOT.parents[2] or TASK_ROOT.parents[2] in args.receipt_dir.resolve().parents:
        raise ValueError('publication receipts must remain outside the clean repository')

    results = {r['sample_id']: r['receipt'] for r in generation['results']}
    if set(results) != set(generation['selected_sample_ids']) or not results:
        raise ValueError('generation sample accounting mismatch')
    if {p.name for p in args.payload.iterdir()} != set(results):
        raise ValueError('payload directory differs from the exact audited sample set')
    if args.scope == 'validation':
        if args.media_audit is None:
            p.error('Validation publication requires the complete real media audit')
        audit = json.loads(args.media_audit.read_text())
        if not audit['passed'] or audit['producing_commit'] != commit or {r['sample_id'] for r in audit['samples']} != set(results):
            raise ValueError('Validation media audit mismatch')
        for sample in audit['samples']:
            if not sample['passed'] or sample['files'] != results[sample['sample_id']]['files']:
                raise ValueError('Validation media audit file hashes differ')
        prefix = f'validation/{TASK_ID}_{TASK_NAME}/runs/{args.run_id}/gate-b/'
    else:
        prefix = f'final/taxonomy/{TASK_ID}_{TASK_NAME}/'
        if args.final_plan is None:
            p.error('Final publication requires the fresh trusted canonical Final planner result')
        plan = json.loads(args.final_plan.read_text())
        if (plan.get('workflow'), plan.get('task_id'), plan.get('task_name'), plan.get('canonical_s3_prefix')) != ('engineering-workflow/3.5.0', TASK_ID, TASK_NAME, 's3://' + OUTPUT_BUCKET + '/' + prefix):
            raise ValueError('Final plan does not identify this canonical task destination')
        if not plan.get('standard_write_allowed') or plan.get('disposition') not in ('EMPTY_CANONICAL_PREFIX', 'VALIDATED_CANONICAL_RESUME'):
            raise ValueError('Final planner prohibits publication')
    objects = {}
    for sample_id, receipt in sorted(results.items()):
        folder = args.payload / sample_id
        validate_sample_directory(folder, expected_commit=commit)
        if sample_id not in generation['selected_sample_ids']:
            raise ValueError('sample ordinal outside frozen clip scope')
        metadata = json.loads((folder / 'metadata.json').read_text())
        validate_metadata(metadata, sample_id=sample_id, expected_commit=commit)
        if metadata['task'] != {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'rv2v'} or metadata['identity']['sample_fingerprint'] != receipt['sample_fingerprint']:
            raise ValueError('task/sample identity mismatch')
        for name in FILES:
            record = receipt['files'][name]
            verify_file(folder / name, record)
            if record['bytes'] <= 0 or record['bytes'] > (64 << 20):
                raise ValueError('unexpected payload object size')
            objects[prefix + sample_id + '/' + name] = (folder / name, record)
    s3 = boto3.client('s3', region_name='us-east-2', config=Config(retries={'mode': 'standard', 'max_attempts': 5}))
    if s3.get_bucket_versioning(Bucket=OUTPUT_BUCKET).get('Status') != 'Enabled':
        raise ValueError('versioned publication bucket is required')
    existing = []
    for page in s3.get_paginator('list_objects_v2').paginate(Bucket=OUTPUT_BUCKET, Prefix=prefix):
        existing.extend(page.get('Contents', []))
    if args.scope == 'final' and len(existing) != plan['existing_object_count']:
        raise ValueError('Final planner inventory count is stale; obtain a fresh trusted plan')
    if any(item['Key'] not in objects for item in existing):
        raise ValueError('destination contains objects outside this validated run inventory')
    records = []
    for key, (path, expected) in sorted(objects.items()):
        meta = {'task-id': TASK_ID, 'pipeline-commit': commit,
                'source-inventory-sha256': generation['source_inventory_digest'], 'sha256': expected['sha256']}
        record = publish_file(s3, path, key, expected, meta)
        records.append(record)
        print(json.dumps(record), flush=True)
    report = {'schema': 'task492-payload-publication/1', 'scope': args.scope,
              'generation_run_id': args.run_id, 'producing_commit': commit,
              's3_prefix': 's3://' + OUTPUT_BUCKET + '/' + prefix, 'source_inventory_digest': generation['source_inventory_digest'],
              'sample_ids': sorted(results), 'sample_count': len(results), 'payload_object_count': len(records),
              'payload_bytes': sum(r['bytes'] for r in records), 'objects': records,
              'created_objects': sum(r['action'] == 'created' for r in records),
              'reused_objects': sum(r['action'] == 'reused_verified' for r in records),
              'passed': True}
    receipt_path = args.receipt_dir / ('publication-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + uuid.uuid4().hex[:12] + '.json')
    write_json_new(receipt_path, report)
    print(json.dumps({'receipt': str(receipt_path), **{k: v for k, v in report.items() if k != 'objects'}}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
