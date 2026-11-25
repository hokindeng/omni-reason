import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.pipeline import generate,sha,decoded_frames,packet_timing,probe,quality
spec=importlib.util.spec_from_file_location('entry',ROOT/'scripts/generate.py')
entry=importlib.util.module_from_spec(spec); spec.loader.exec_module(entry)

class PipelineTests(unittest.TestCase):
 def test_shards_partition_and_first_n(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'manifest.jsonl'
   p.write_text(''.join(json.dumps({'index':i,'video':f'{i}.mp4'})+'\n' for i in range(1,30)))
   parts=[[r['index'] for r in entry.rows(p,s,4,None)] for s in range(4)]
   self.assertEqual(sorted(sum(parts,[])),list(range(1,30)))
   self.assertEqual([r['index'] for r in entry.rows(p,0,4,2)],[1,5])

 def test_native_media_repro_resume_and_conflict(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); source=p/'source.mp4'
   subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=128x96:rate=24:duration=2',
                   '-vf','lutyuv=y=if(lt(val\\,64)\\,0\\,if(gt(val\\,192)\\,255\\,val))',
                   '-c:v','libx264','-crf','18','-profile:v','high','-bf','0','-threads','1','-pix_fmt','yuv420p','-output_ts_offset','0.041',str(source)],check=True)
   row={'bucket':'fixture','key':'source.mp4','version_id':'test-version','sha256':sha(source),
        'size':source.stat().st_size,'index':1,'video':'source.mp4','split':'test','upstream_revision':'fixture'}
   a=generate(row,source,p/'a','a'*40); b=generate(row,source,p/'b','a'*40)
   def luma(file):
    return subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(file),'-map','0:v:0','-an',
       '-filter_threads','1','-vf','extractplanes=y','-threads','1','-fps_mode','passthrough','-pix_fmt','gray','-f','hash','-hash','sha256','-'])
   self.assertGreaterEqual(quality(source,Path(a['path'])/'input_video.mp4',neutralize=True)['psnr_db'],35)
   self.assertEqual(sha(source),sha(Path(a['path'])/'target_video.mp4'))
   self.assertEqual(a['metadata']['optional']['target_encoding'],'original-h264-copy')
   files=lambda r:{f.relative_to(r).as_posix():sha(f) for f in r.rglob('*') if f.is_file()}
   self.assertEqual(files(Path(a['path'])),files(Path(b['path'])))
   self.assertTrue(generate(row,source,p/'a','a'*40)['resumed'])
   (Path(a['path'])/'input_video.mp4').write_bytes(b'changed')
   with self.assertRaisesRegex(ValueError,'resume payload conflict'):
    generate(row,source,p/'a','a'*40)

 def test_mp4v_target_has_bounded_quality_and_browser_profile(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); source=p/'source.mp4'
   subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=128x96:rate=24:duration=2',
                   '-c:v','mpeg4','-q:v','3','-threads','1','-pix_fmt','yuv420p',str(source)],check=True)
   row={'bucket':'fixture','key':'source.mp4','version_id':'test-version','sha256':sha(source),
        'size':source.stat().st_size,'index':1,'video':'source.mp4','split':'test','upstream_revision':'fixture'}
   result=generate(row,source,p/'output','b'*40); target=Path(result['path'])/'target_video.mp4'
   self.assertEqual(probe(source)['codec'],'mpeg4')
   self.assertEqual(probe(target)['codec'],'h264')
   self.assertEqual(probe(target)['profile'],'High')
   self.assertGreaterEqual(quality(source,target)['ssim'],.95)
   self.assertEqual(packet_timing(source),packet_timing(target))
   self.assertEqual(result['metadata']['optional']['target_encoding'],'h264-high-crf18-vbv8m-shared-decode')
   self.assertFalse(result['metadata']['optional']['audit']['original_target_bytes'])

if __name__=='__main__': unittest.main()
