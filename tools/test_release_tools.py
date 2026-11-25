"""Synthetic local contract tests; no remote requests, source data or model calls."""
import copy
import hashlib
import io
from pathlib import Path
import tempfile
import unittest

from release_tools import choose_benchmark,download,safe_path,verify

class ReleaseTests(unittest.TestCase):
    def fixture(self):
        uid='tv2v:Task_1/example'
        assets=[{'asset_id':r,'path':r+'.txt','sample_uid':uid,'role':r,'bytes':3,'sha256':'a'*64} for r in ['input','target','prompt']]
        samples=[{'sample_uid':uid,'task_key':'tv2v:Task_1','source_sample_id':'example','conditioning':'prompt-guided','asset_ids':[a['asset_id'] for a in assets]}]
        decisions=[{'asset_id':a['asset_id'],'decision':'allow','sha256':'a'*64,'license':'fixture','attribution':'synthetic','evidence_ref':'fixture-v1'} for a in assets]
        return samples,assets,decisions

    def test_permission_is_required_for_every_asset(self):
        s,a,d=self.fixture()
        self.assertEqual(len(choose_benchmark(s,a,d)[0]),1)
        self.assertEqual(len(choose_benchmark(s,a,[])[0]),0)
        for state in ['hold','deny']:
            changed=copy.deepcopy(d);changed[1]['decision']=state
            self.assertEqual(len(choose_benchmark(s,a,changed)[0]),0)

    def test_identity_checksum_and_evidence_rejections(self):
        for mutation in ['duplicate','cross_sample','checksum','no_evidence','unknown','reference_missing','task_identity','duplicate_path']:
            s,a,d=self.fixture()
            if mutation=='duplicate':a.append(a[0])
            elif mutation=='cross_sample':a[0]['sample_uid']='rv2v:Task_1/example'
            elif mutation=='checksum':d[0]['sha256']='b'*64
            elif mutation=='no_evidence':d[0]['evidence_ref']=None
            elif mutation=='unknown':d.append(dict(d[0],asset_id='unknown'))
            elif mutation=='reference_missing':s[0]['conditioning']='reference-guided'
            elif mutation=='task_identity':s[0]['task_key']='rv2v:Task_1'
            elif mutation=='duplicate_path':a[1]['path']=a[0]['path']
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):choose_benchmark(s,a,d)

    def test_path_escape_symlink_and_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);(p/'ok').write_bytes(b'abc')
            m=[{'path':'ok','bytes':3,'sha256':hashlib.sha256(b'abc').hexdigest()}]
            self.assertEqual(verify(p,m)['files'],1)
            (p/'ok').write_bytes(b'abd')
            with self.assertRaises(ValueError):verify(p,m)
            for path in ['../escape','/absolute','a\\b']:
                with self.assertRaises(ValueError):safe_path(p,path)
            (p/'link').symlink_to(p/'ok')
            with self.assertRaises(ValueError):safe_path(p,'link')

    def test_downloader_uses_only_verified_explicit_manifest_and_no_overwrite(self):
        class Response(io.BytesIO):
            def geturl(self):return 'https://example.invalid/synthetic'
        class Opener:
            def __init__(self,body):self.body=body;self.calls=0
            def open(self,*args,**kwargs):self.calls+=1;return Response(self.body)
        row={'path':'payload','bytes':3,'sha256':hashlib.sha256(b'abc').hexdigest(),'url':'https://example.invalid/synthetic','permission':'allow','license':'fixture','evidence_ref':'fixture-v1'}
        with tempfile.TemporaryDirectory() as folder:
            opener=Opener(b'abc')
            self.assertEqual(download(folder,[row],opener)['files'],1)
            with self.assertRaises(ValueError):download(folder,[row],opener)
            self.assertEqual(opener.calls,1)
            self.assertEqual((Path(folder)/'payload').read_bytes(),b'abc')
        for change in [{'permission':'hold'},{'url':'http://example.invalid/a'},{'sha256':'etag'}]:
            opener=Opener(b'abc')
            with tempfile.TemporaryDirectory() as folder,self.assertRaises(ValueError):download(folder,[row|change],opener)
            self.assertEqual(opener.calls,0)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):download(folder,[row],Opener(b'bad'))
            self.assertFalse((Path(folder)/'payload').exists())
            self.assertTrue((Path(folder)/'payload.partial').exists())

if __name__=='__main__':unittest.main()
