import copy,json,tempfile,unittest,sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.pipeline import team_prompt as kits
from src.pipeline.config import RAW_ARCHIVES

class KitScopeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'kits.json'
        self.a='train:SNGS-060:frames-000000-000149';self.b='train:SNGS-060:frames-000005-000154'
        self.rows=[dict(logical_source_id=self.a,label_sha256='a'*64,ordinal=0),dict(logical_source_id=self.b,label_sha256='a'*64,ordinal=1)]
        self.record=dict(source_uri=RAW_ARCHIVES['train']['uri'],label_sha256='a'*64,players={'left':'white shirts','right':'green shirts'},goalkeepers={},required_goalkeeper_teams=[])
        self.catalog=dict(schema_version='task433-kit-bindings/1',records={self.a:self.record},excluded_windows={self.b:dict(label_sha256='a'*64,reason='UNOBSERVED_GOALKEEPER_APPEARANCE')})
        self.save();self.patcher=patch.object(kits,'CATALOG',self.path);self.patcher.start();self.addCleanup(self.patcher.stop)
    def save(self):self.path.write_text(json.dumps(self.catalog))
    def test_explicit_exclusion_does_not_change_survivor_ordinal(self):
        self.assertEqual(kits.qualified_ordinals(self.rows),[0])
        with self.assertRaisesRegex(ValueError,'UNVERIFIED'):kits.binding_for(self.b,'a'*64)
    def test_unknown_new_source_cannot_disappear(self):
        with self.assertRaisesRegex(ValueError,'SCOPE_MANIFEST_DRIFT'):kits.qualified_ordinals(self.rows+[dict(logical_source_id='extra',label_sha256='a'*64,ordinal=2)])
    def test_exclusion_is_bound_to_label_identity(self):
        altered=copy.deepcopy(self.rows);altered[1]['label_sha256']='b'*64
        with self.assertRaisesRegex(ValueError,'EXCLUSION_LABEL_DRIFT'):kits.qualified_ordinals(altered)
    def test_one_window_cannot_be_included_and_excluded(self):
        self.catalog['excluded_windows'][self.a]=dict(label_sha256='a'*64,reason='conflict');self.save()
        with self.assertRaisesRegex(ValueError,'SCOPE_OVERLAP'):kits.qualified_ordinals(self.rows)
    def test_cache_not_stale_after_catalog_replacement(self):
        self.assertEqual(kits.binding_for(self.a,'a'*64)['players']['left'],'white shirts')
        self.catalog['records'][self.a]['players']['left']='yellow-and-black shirts';self.save()
        self.assertEqual(kits.binding_for(self.a,'a'*64)['players']['left'],'yellow-and-black shirts')
