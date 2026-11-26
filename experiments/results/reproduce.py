"""Download verified numerical inputs and reproduce the paper results on CPU."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'toolkit'))
from omni_data import core, delivery
from recompute import recompute
from report import render

SHIPPED = ROOT / 'experiments/results/paper-results.tar.gz'
spec = importlib.util.spec_from_file_location('restore_resources', ROOT / 'tools/restore_source_resources.py')
resources = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resources)


def run(output, profile=None, archive=None):
    output = Path(output).absolute()
    # Refuse symlink destinations before touching the output tree.
    for parent in (output, *output.parents):
        core.require(not parent.is_symlink(), 'Output must not contain symlinks')
    index = json.loads((ROOT / 'tools/release/source-resources.json').read_text())
    selected = next(a for a in index['archives'] if a['id'] == 'results')
    if archive is None and SHIPPED.is_file():
        archive = SHIPPED
        print('1/3 Using the results archive shipped with this repository.', flush=True)
    elif archive is None:
        bucket, key = selected['uri'][5:].split('/', 1)
        manifest = {'schema': 'omni-download/1', 'files': [{
            'path': 'paper-results.tar.gz', 'bytes': selected['bytes'],
            'sha256': selected['sha256'], 'access': 'direct',
            'source': {'kind': 's3', 'bucket': bucket, 'key': key}
        }]}
        manifest_path = core.safe(output, 'download.json')
        core.put(manifest_path, core.canonical(manifest))
        print('1/3 Downloading or reusing verified numerical inputs (about 8 MB).', flush=True)
        delivery.fetch(manifest_path, core.safe(output, 'downloads'),
                       max_bytes=selected['bytes'], profile=profile)
        archive = output / 'downloads/paper-results.tar.gz'
    else:
        print('1/3 Using the supplied numerical archive; checksum verification follows.', flush=True)
    core.require(resources.digest(archive) == selected['sha256'],
                 'Expected the paper-results archive declared in source-resources.json')
    print('2/3 Preparing checksum-bound inputs in the output directory.', flush=True)
    input_root = core.safe(output, 'inputs')
    data_root = core.safe(input_root, 'experiments/results')
    source = ROOT / 'experiments/results'
    manifest_raw = (source / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    core.put(core.safe(data_root, 'manifest.json'), manifest_raw)
    for name in manifest['files']:
        path = core.safe(source, name)
        if path.is_file():
            core.put(core.safe(data_root, name), path.read_bytes())
    resources.restore(archive=archive, group='results', output_root=input_root)
    print('3/3 Recomputing saved judgments and measurements; no model or Judge calls.', flush=True)
    result = recompute(data_root)
    core.put(core.safe(output, 'results.json'), core.canonical(result))
    core.put(core.safe(output, 'results.md'), render(result).encode())
    return {'status': result['status'], 'report': str(output / 'results.md'),
            'numbers': str(output / 'results.json'), 'input_files_verified': result['input_files_verified']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('work/paper-results'))
    parser.add_argument('--profile', help='Granted AWS profile; omit on an authorized EC2 role')
    parser.add_argument('--archive', type=Path, help='Use another copy of the results archive (default: the one shipped in experiments/results/)')
    args = parser.parse_args()
    try:
        result = run(**vars(args))
    except Exception as error:
        parser.exit(1, f'Paper reproduction failed: {error}\n'
                    'For access errors, follow docs/access.md. For an existing-file conflict, '
                    'keep that directory and choose a new --output.\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
