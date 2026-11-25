"""Revalidate copied inputs on a new host without changing the run's identity.

Paths must be restored to their original absolute locations. Input bytes and
topology stay pinned; inode/device identities may change after a verified copy.
"""
import argparse
from pathlib import Path
from .common import read,sha,write_json
from .entry import identity


def activate(run,checkpoint=None):
    run=Path(run).resolve();bundle=read(run/'bundle.json');identities={}
    skip=set()
    if checkpoint:
        complete=read(Path(checkpoint)/'complete.json')
        if complete['kind']!='full' or complete['binding']!={'bundle_sha256':sha(run/'bundle.json')}:
            raise ValueError('Recovery checkpoint belongs to a different run')
        if complete['weights']:
            skip={'init_weights','parent_phase'}
    for name,record in bundle['inputs'].items():
        if name in skip:continue
        if sha(record['path'])!=record['sha256']:
            raise ValueError('Copied input hash mismatch: '+name)
        identities[name]=identity(record['path'])
    prepared=None
    if 'prepared_manifest' in bundle['inputs']:
        proof=read(bundle['inputs']['prepared_manifest']['path'])
        for key,record in proof['files'].items():
            if sha(record['path'])!=proof['binding'][key]['sha256']:
                raise ValueError('Copied manifest hash mismatch: '+key)
            record['identity']=identity(record['path'])
        target=run/'recovery-prepared.json'
        write_json(target,proof,replace=True)
        prepared=dict(path=str(target),sha256=sha(target))
    result=dict(bundle_sha256=sha(run/'bundle.json'),identities=identities,prepared_manifest=prepared,
                skipped_nonresume_inputs=sorted(skip),policy='identical content, identical absolute paths')
    write_json(run/'activation.json',result,replace=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--checkpoint')
    a=p.parse_args();activate(a.run,a.checkpoint)
    print('PASS: copied input SHA256s verified; original bundle identity preserved')


if __name__=='__main__':main()

