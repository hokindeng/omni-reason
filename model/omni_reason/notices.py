"""Carry the model's component agreements alongside downloads and exports."""
import hashlib
import json
from pathlib import Path
from .assets import RESOURCES, within


def files():
    rows = json.loads((RESOURCES/'licenses.json').read_text())['files']
    if len({r['path'] for r in rows}) != len(rows):
        raise ValueError('Duplicate component notice destination')
    result = []
    for row in rows:
        source = within(RESOURCES, row['resource'])
        raw = source.read_bytes()
        if len(raw) != row['bytes'] or hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('Bundled component notice differs: '+row['resource'])
        result.append((row, raw))
    return result


def install(root):
    """Copy verified notices; preserve and report existing conflicting files."""
    root = Path(root).resolve()
    pending = []
    for row, raw in files():
        path = within(root, row['path'])
        if path.exists() and (not path.is_file() or path.read_bytes() != raw):
            raise ValueError('Existing component notice differs; preserve it and use a new directory: '+str(path))
        pending.append((path, row, raw))
    for path, row, raw in pending:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            try:
                with path.open('xb') as stream:stream.write(raw)
            except FileExistsError:
                if path.read_bytes() != raw:raise ValueError('Component notice changed concurrently: '+str(path)) from None
    return {row['path']:{k:row[k] for k in ('bytes','sha256')} for _,row,_ in pending}
