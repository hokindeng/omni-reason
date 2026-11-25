"""Behavioral checks for configuration-only planning and local-input workflows."""
from pathlib import Path
import hashlib
import json
import os
import time
import unittest
from omni_data import core, examples, media, workflow

TASK_SOURCE = '''from omni_data import media
TASK={'id':'LocalInput','name':'reverse-time','modality':'tv2v','description':'Reverse time, preserving frame appearance.'}
RECORDS=[]
def configure(parameters, records):
    global RECORDS
    RECORDS=records
def build_sample(index, seed):
    row=RECORDS[index-1]
    p=media.probe(row['input']);frames=media.decode(row['input'],p['width'],p['height'])
    return {'width':p['width'],'height':p['height'],'fps':p['fps'],
            'input':frames,'target':list(reversed(frames)),
            'prompt':'Reverse the temporal order of the video without changing the contents of each frame.',
            'source_dataset':row['source']['dataset'],'source_sample_id':row['id'],
            'source_uri':row['source']['uri'],'asset_origin':row['source']['asset_origin']}
def check_semantics(directory, metadata):
    p=metadata['media']['input'];a=media.decode(directory/'input_video.mp4',p['width'],p['height'])
    b=media.decode(directory/'target_video.mp4',p['width'],p['height'])
    if len(a)!=len(b): return ['frame count changed']
    error=sum(abs(x-y) for f,g in zip(reversed(a),b) for x,y in zip(f,g))/(len(a)*len(a[0]))
    return [] if error<3 else ['target is not the time reversal of input']
'''


class ConfigurationWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(os.environ.get('OMNI_ACCEPTANCE_ROOT', 'acceptance/configuration'))
        cls.root=root/str(time.time_ns());cls.root.mkdir(parents=True)
        sample=examples.build('tv2v',7,3)
        cls.clip=media.encode_video(sample['input'],sample['width'],sample['height'],sample['fps'])

    def setUp(self):
        self.work=self.root/self._testMethodName;self.work.mkdir()
        (self.work/'task.py').write_text(TASK_SOURCE)
        (self.work/'input.mp4').write_bytes(self.clip)
        self.row={'id':'real-001','input':'input.mp4','source':{'dataset':'owned-fixture','uri':'local://original/real-001','asset_origin':'procedural local test input'}}
        self.inputs=self.work/'inputs.json'
        self.inputs.write_text(json.dumps({'schema':'omni-user-inputs/1','records':[self.row]}))
        self.cfg={'schema':'omni-task-config/1','task_file':'task.py','output':'data','count':1,'seed':0,'parameters':{},'input_manifest':'inputs.json'}
        self.config=self.work/'config.json';self.save()

    def save(self):self.config.write_text(json.dumps(self.cfg))

    def test_plan_does_not_import_code_or_write_output(self):
        (self.work/'task.py').write_text("raise RuntimeError('must not execute during planning')\n")
        before={str(p.relative_to(self.work)) for p in self.work.rglob('*')}
        result=workflow.plan(self.config)
        self.assertEqual(result['status'],'PLAN_ONLY')
        self.assertEqual(before,{str(p.relative_to(self.work)) for p in self.work.rglob('*')})
        self.assertFalse((self.work/'data').exists())

    def test_input_source_and_semantics_survive_roundtrip(self):
        result=workflow.run(self.config);self.assertEqual(result['created'],1)
        definition,records=core.samples(self.work/'data');md=records[0][1]
        self.assertEqual(md['source']['sample_id'],'real-001')
        self.assertEqual(md['source']['dataset'],'owned-fixture')
        self.assertEqual(workflow.run(self.config,validate_only=True)['semantic'],'PASS')
        before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.work/'data').rglob('*') if p.is_file()}
        self.assertEqual(workflow.run(self.config)['skipped'],1)
        self.assertEqual(before,{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.work/'data').rglob('*') if p.is_file()})

    def test_changed_parameter_cannot_reuse_data(self):
        workflow.run(self.config);self.cfg['parameters']={'variation':'changed'};self.save()
        with self.assertRaises(ValueError):workflow.run(self.config)

    def test_changed_input_bytes_cannot_reuse_data(self):
        workflow.run(self.config)
        with (self.work/'input.mp4').open('ab') as f:f.write(b'changed source')
        with self.assertRaises(ValueError):workflow.run(self.config)

    def test_source_identity_cannot_default_to_procedural(self):
        p=self.work/'task.py';p.write_text(p.read_text().replace("'source_uri':row['source']['uri']", "'source_uri':'generator://wrong'"))
        with self.assertRaisesRegex(ValueError,'preserve declared'):workflow.run(self.config)

    def test_duplicate_source_ids_rejected(self):
        self.inputs.write_text(json.dumps({'schema':'omni-user-inputs/1','records':[self.row,self.row]}))
        with self.assertRaisesRegex(ValueError,'duplicate'):workflow.plan(self.config)

    def test_missing_inputs_and_excess_count_rejected_before_output(self):
        self.cfg['count']=2;self.save()
        with self.assertRaisesRegex(ValueError,'exceeds'):workflow.plan(self.config)
        self.cfg['count']=1;self.row['input']='missing.mp4';self.save()
        self.inputs.write_text(json.dumps({'schema':'omni-user-inputs/1','records':[self.row]}))
        with self.assertRaisesRegex(ValueError,'missing'):workflow.plan(self.config)
        self.assertFalse((self.work/'data').exists())

    def test_traversal_and_output_input_overlap_rejected(self):
        self.row['input']='../outside.mp4'
        self.inputs.write_text(json.dumps({'schema':'omni-user-inputs/1','records':[self.row]}))
        with self.assertRaisesRegex(ValueError,'unsafe'):workflow.plan(self.config)
        self.row['input']='input.mp4';self.inputs.write_text(json.dumps({'schema':'omni-user-inputs/1','records':[self.row]}))
        self.cfg['output']='.';self.save()
        with self.assertRaisesRegex(ValueError,'contain'):workflow.plan(self.config)

    def test_generated_scaffold_refuses_existing_directory(self):
        dest=self.work/'created'
        self.assertEqual(workflow.init_task(dest,'rv2v')['status'],'CREATED')
        self.assertEqual(workflow.plan(dest/'config.json')['count'],5)
        with self.assertRaisesRegex(ValueError,'already exists'):workflow.init_task(dest,'rv2v')

    def test_report_matches_numeric_totals_and_escapes_labels(self):
        result={'status':'PASS_OFFLINE_CORE_AGGREGATION','model':'<script>unsafe</script>','run':'test','setting':'full',
                'task_pass':1,'task_denominator':1,'coverage':{'Pass':3,'Fail':2},'output_binding':'MATCHED_IMPORT',
                'per_task':[{'task_key':'tv2v:X','sample_slots':5,'task_pass':True,'outcomes':{'Pass':3,'Fail':2}}]}
        source=self.work/'result.json';source.write_text(json.dumps(result));out=self.work/'report.html'
        receipt=workflow.report(source,out)
        self.assertEqual(receipt['task_pass'],1);self.assertEqual(receipt['task_denominator'],1)
        self.assertIn('1 / 1',out.read_text());self.assertNotIn('<script>',out.read_text())
        self.assertIn('tv2v:X',out.read_text())


if __name__=='__main__':unittest.main()
