import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import load_candidates, choose, catalog_paths
from src.source import parse_tracks, family_of, Sequence
from src.config import PROMPT
from core.metadata import compute_sample_fingerprint, validate_canonical_sample_id


class Task530Tests(unittest.TestCase):
    def test_recursion(self):
        tracks, kids = parse_tracks('1 0 2 0\n2 3 5 1\n3 3 9 1\n4 6 9 2\n5 6 9 2\n6 0 9 0')
        self.assertEqual(family_of(1,kids),{1,2,3,4,5})
        self.assertEqual(family_of(2,kids),{2,4,5})

    def test_malformed_tracks(self):
        for text in ['1 0 2 9', '1 0 2 2\n2 3 4 1', '1 0 2 0\n1 3 5 0', '1 3 2 0']:
            with self.assertRaises(ValueError):parse_tracks(text)

    def test_exact_inclusive_transition(self):
        t,k = parse_tracks('1 0 2 0\n2 3 9 1\n3 3 9 1')
        ids=family_of(1,k)
        self.assertEqual({i for i in ids if t[i][0]<=2<=t[i][1]},{1})
        self.assertEqual({i for i in ids if t[i][0]<=3<=t[i][1]},{2,3})

    def test_first_n_and_coverage(self):
        cases = load_candidates(ROOT/'config/validation-candidates.json')
        self.assertEqual(len(cases),8)
        self.assertEqual(choose(cases,4),cases[:4])
        for n in [0,-1,9]:
            with self.assertRaises(ValueError):choose(cases,n)
        for a,b in [(0,4),(2,7)]:
            self.assertEqual((cases[a]['sequence'],cases[a]['start'],cases[a]['end']),
                             (cases[b]['sequence'],cases[b]['start'],cases[b]['end']))
            self.assertNotEqual(cases[a]['mother'],cases[b]['mother'])

    def test_candidate_duplicate_rejected(self):
        doc=json.loads((ROOT/'config/validation-candidates.json').read_text())
        doc['cases'][1]=dict(doc['cases'][0],ordinal=2)
        with tempfile.TemporaryDirectory(prefix='task530-test-') as d:
            p=Path(d)/'selection.json';p.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):load_candidates(p)

    def test_reference_changes_fingerprint(self):
        m={'task':{'id':'Task_530'},'source':{'sample_id':'1'},'reference':{'assets':[{'sha256':'a'*64}]},'optional':{}}
        altered=copy.deepcopy(m);altered['reference']['assets'][0]['sha256']='b'*64
        self.assertNotEqual(compute_sample_fingerprint(m),compute_sample_fingerprint(altered))

    def test_sample_id(self):
        name='query_cell_descendant_lineage_tracking_video'
        valid='Task_530_'+name+'_000000001'
        self.assertEqual(validate_canonical_sample_id(valid,task_id='Task_530',task_name=name),valid)
        for bad in ['01_125',valid.replace('530','531'),valid[:-1]]:
            with self.assertRaises(ValueError):validate_canonical_sample_id(bad,task_id='Task_530',task_name=name)

    def test_reference_prompt(self):
        self.assertIn('reference image',PROMPT)
        self.assertIn('frame count',PROMPT)
        self.assertIn('subsequent descendants',PROMPT)
        self.assertNotIn('circled in the first frame of the input',PROMPT)

    def test_source_hash_rejection(self):
        with tempfile.TemporaryDirectory(prefix='task530-test-') as d:
            s=object.__new__(Sequence);s.cache=Path(d)
            key='key';p=Path(d)/(hashlib.sha256(key.encode()).hexdigest()+'.bin');p.write_bytes(b'bad')
            s.records={key:{'bytes':3,'sha256':'0'*64,'version_id':'version'}}
            with self.assertRaises(ValueError):s.read(key)

    def test_vendored_validator(self):
        self.assertEqual((ROOT/'core/metadata.py').read_bytes(),(ROOT.parents[2]/'reference/metadata_contract/core/base.py').read_bytes())

    def test_default_catalog_unchanged(self):
        self.assertEqual(catalog_paths(ROOT,'validation'),
                         (ROOT/'config/validation-candidates.json',ROOT/'config/source-ledger.json'))
        with self.assertRaises(ValueError):catalog_paths(ROOT,'unrecognized')

    def test_catalog_binding_rejects_changed_source(self):
        with tempfile.TemporaryDirectory(prefix='task530-catalog-') as d:
            root=Path(d);(root/'config').mkdir()
            for name in ['hela-census-candidates.json','hela-source-ledger.json']:
                (root/'config'/name).write_text('{}')
            (root/'config/hela-quality-census.json').write_text(json.dumps({
                'selection_sha256':'0'*64,'source_ledger_sha256':'1'*64}))
            with self.assertRaises(ValueError):catalog_paths(root,'hela-census')

    def test_frozen_hela_catalog_and_one_query_per_anchor(self):
        selection,_=catalog_paths(ROOT,'hela-census')
        cases=load_candidates(selection)
        self.assertEqual(len(cases),112)
        self.assertEqual(len({(c['sequence'],c['mother']) for c in cases}),112)
        self.assertEqual(choose(cases,2),cases[:2])
        for seq,count in [('01',34),('02',78)]:
            self.assertEqual(sum(c['sequence']==seq for c in cases),count)


if __name__=='__main__':unittest.main()
