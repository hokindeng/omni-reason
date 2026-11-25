"""External evidence cannot replace or bypass the sealed qualification base."""
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.pipeline import context_qualification as q

class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'catalog.json'
        self.base=json.loads(q.QUALIFICATION_PATH.read_bytes())
        self.catalog=copy.deepcopy(self.base)
        self.catalog['base_qualification_sha256']=q.QUALIFICATION_SHA256
    def save(self):
        data=json.dumps(self.catalog,sort_keys=True).encode()
        self.path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()
    def test_default_retains_embedded_records(self):
        self.assertEqual(q.read_qualification(),self.base['windows'])
    def test_external_extension_is_data(self):
        self.catalog['windows']['additional-source']={'status':'PENDING'}
        self.assertEqual(q.read_qualification(self.path,self.save()),self.catalog['windows'])
    def test_path_and_hash_required_together(self):
        for args in [(self.path,None),(None,'a'*64)]:
            with self.assertRaisesRegex(q.QualificationError,'REQUIRES_PATH_AND_SHA256'):q.read_qualification(*args)
    def test_wrong_digest_rejected(self):
        self.save()
        with self.assertRaisesRegex(q.QualificationError,'DIGEST_MISMATCH'):q.read_qualification(self.path,'a'*64)
    def test_bad_hash_rejected(self):
        with self.assertRaisesRegex(q.QualificationError,'INVALID_SHA256'):q.read_qualification(self.path,'x')
    def test_wrong_policy_prompt_and_base_rejected(self):
        for field in ['policy','prompt_template_sha256','base_qualification_sha256']:
            with self.subTest(field=field):
                original=self.catalog[field];self.catalog[field]='wrong'
                with self.assertRaisesRegex(q.QualificationError,'POLICY_OR_BASE'):q.read_qualification(self.path,self.save())
                self.catalog[field]=original
    def test_existing_pass_cannot_change_or_disappear(self):
        key=next(k for k,v in self.base['windows'].items() if v['status']=='PASS')
        for replacement in [None,{'status':'PENDING'}]:
            self.catalog['windows']=copy.deepcopy(self.base['windows'])
            if replacement is None:del self.catalog['windows'][key]
            else:self.catalog['windows'][key]=replacement
            with self.assertRaisesRegex(q.QualificationError,'BASE_PASS_CHANGED'):q.read_qualification(self.path,self.save())
    def test_invalid_records_rejected(self):
        self.catalog['windows']=[]
        with self.assertRaisesRegex(q.QualificationError,'INVALID_RECORDS'):q.read_qualification(self.path,self.save())

if __name__=='__main__':unittest.main()
