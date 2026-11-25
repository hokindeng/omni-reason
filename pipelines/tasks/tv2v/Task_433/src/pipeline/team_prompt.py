"""Explicit, source-bound kit conditioning. No arbitrary team-color permutation."""
import json
from functools import lru_cache
from pathlib import Path
from .config import PROMPT, RAW_ARCHIVES

CATALOG = Path(__file__).resolve().parents[2] / 'source_manifests' / 'kit_bindings.json'


@lru_cache(maxsize=2)
def _read_catalog(path, inode, mtime_ns, size):
    source = Path(path)
    data = json.loads(source.read_text())
    after = source.stat()
    if (after.st_ino, after.st_mtime_ns, after.st_size) != (inode, mtime_ns, size):
        raise ValueError('KIT_CATALOG_CHANGED_DURING_READ')
    return data


def catalog_snapshot():
    current = CATALOG.stat()
    return _read_catalog(str(CATALOG), current.st_ino, current.st_mtime_ns, current.st_size)


def qualified_ordinals(candidates):
    """Apply the documented kit scope without dropping unknown candidates."""
    catalog = catalog_snapshot()
    exclusions = catalog.get('excluded_windows', {})
    ids = {row['logical_source_id'] for row in candidates}
    if ids != set(catalog['records']) | set(exclusions):
        raise ValueError('KIT_SCOPE_MANIFEST_DRIFT')
    if set(catalog['records']) & set(exclusions):
        raise ValueError('KIT_SCOPE_OVERLAP')
    selected = []
    for row in candidates:
        key = row['logical_source_id']
        if key in exclusions:
            if exclusions[key]['label_sha256'] != row['label_sha256']:
                raise ValueError('KIT_EXCLUSION_LABEL_DRIFT')
            continue
        binding_for(key, row['label_sha256'])
        selected.append(row['ordinal'])
    return selected


def binding_for(logical_source_id, label_sha256):
    catalog = catalog_snapshot()
    if catalog.get('schema_version') != 'task433-kit-bindings/1':
        raise ValueError('KIT_CATALOG_SCHEMA_INVALID')
    record = catalog['records'].get(logical_source_id)
    if record is None:
        raise ValueError('UNVERIFIED_TEAM_KIT_MAPPING: ' + logical_source_id)
    if record['label_sha256'] != label_sha256:
        raise ValueError('KIT_LABEL_IDENTITY_DRIFT')
    split = logical_source_id.split(':')[0]
    if record['source_uri'] != RAW_ARCHIVES[split]['uri']:
        raise ValueError('KIT_SOURCE_IDENTITY_DRIFT')
    return record


def render_prompt(record, goalkeeper_teams):
    players = record['players']
    if set(players) != {'left', 'right'} or any(not isinstance(v, str) or not v.strip() for v in players.values()):
        raise ValueError('BOTH_TEAM_APPEARANCES_REQUIRED')
    if players['left'].strip().casefold() == players['right'].strip().casefold():
        raise ValueError('AMBIGUOUS_TEAM_APPEARANCES')
    if not goalkeeper_teams <= {'left', 'right'}:
        raise ValueError('GOALKEEPER_TEAM_UNKNOWN')
    if goalkeeper_teams != set(record['required_goalkeeper_teams']):
        raise ValueError('GOALKEEPER_COVERAGE_DRIFT')
    if any(not record['goalkeepers'].get(t, '').strip() for t in goalkeeper_teams):
        raise ValueError('GOALKEEPER_APPEARANCE_REQUIRED')
    text = ("Convert the input soccer video into a synchronized top-down animation on a horizontal soccer pitch. "
            "Represent each visible person with a plain circular marker at their corresponding pitch position.\n\n")
    for team, color in [('left', 'blue'), ('right', 'red')]:
        text += f"Use {color} for the team wearing {players[team]}"
        if team in goalkeeper_teams:
            kit = record['goalkeepers'][team]
            goalkeeper = (kit.removesuffix(' goalkeeper kit') + '-clad goalkeeper'
                          if kit.endswith(' goalkeeper kit') else 'goalkeeper wearing a ' + kit)
            text += f", including their {goalkeeper}"
        text += '. '
    text += 'Use gray for referees and other people without a team.\n\n'
    return text + PROMPT



def prompt_for_window(window):
    row = window.candidate
    record = binding_for(row['logical_source_id'], row.get('label_sha256'))
    teams = {person['team'] for frame in window.public_frames for person in frame if person['role'] == 'goalkeeper'}
    return render_prompt(record, teams)
