import hashlib,json,subprocess,tempfile,unittest,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.pipeline.native64 import *

def fixture_gt():
 def tube(start,end,x):return np.array([[f,x+f*.1,35,x+f*.1+15,60] for f in range(start,end+1)],float)
 return {'labels':['serve','block'],'resolution':{'volleyball/fixture':(180,320)},'nframes':{'volleyball/fixture':96},
         'train_videos':[['volleyball/fixture']],'test_videos':[[]],
         'gttubes':{'volleyball/fixture':{0:[tube(1,50,20)],1:[tube(20,70,190)]}}}

class Native64Contract(unittest.TestCase):
 def test_exact_bounds_and_onset_overlap(self):
  gt=fixture_gt();t=tubes_for_video(gt,'volleyball/fixture')
  facts=window_facts(t,1)
  self.assertEqual(facts['multi_actor_frames'],31)
  self.assertEqual(facts['observed_onsets'],1)
  sources={'volleyball/fixture':{'qualified':True,'cut_frames':[]}}
  c=candidate_windows(gt,sources,stride=8)
  self.assertEqual([(x['start'],x['end']) for x in c],[(1,64),(9,72),(17,80),(25,88),(33,96)])
  sources['volleyball/fixture']['cut_frames']=[64]
  self.assertEqual(candidate_windows(gt,sources,stride=8),[])
 def test_same_actor_labels_not_counted_twice(self):
  gt=fixture_gt();a=gt['gttubes']['volleyball/fixture'][0][0]
  gt['gttubes']['volleyball/fixture'][1]=[a.copy()]
  tubes=tubes_for_video(gt,'volleyball/fixture')
  self.assertEqual(window_facts(tubes,1)['multi_actor_frames'],0)
 def test_reject_missing_gt_frame(self):
  gt=fixture_gt();gt['gttubes']['volleyball/fixture'][0][0]=np.delete(gt['gttubes']['volleyball/fixture'][0][0],3,0)
  with self.assertRaises(ValueError):tubes_for_video(gt,'volleyball/fixture')
 def test_real_media_source_pairing_resume_and_drift(self):
  gt=fixture_gt();commit='1'*40
  with tempfile.TemporaryDirectory() as tmp:
   r=Path(tmp);raw=r/'raw';path=raw/'media/volleyball/fixture.mp4';path.parent.mkdir(parents=True)
   frames=[np.full((180,320,3),(i*3)%256,np.uint8) for i in range(96)]
   encode(frames,path)
   source={'sha256':sha256(path),'archive_uri':'s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_545_multi_person_sports_phase_coordination_visualization_data-pipeline/sources/multisports-hf/volleyball.tar','archive_version_id':'fixture-exact-version'}
   candidate={'video':'volleyball/fixture','start':9,'end':72,'split':'train'}
   out=r/'output';sid=generate_sample(candidate,source,gt,raw,out,commit,'a'*64)
   sample=out/sid
   self.assertEqual(set(x.name for x in sample.iterdir()),{'input_video.mp4','target_video.mp4','metadata.json','prompt.txt'})
   probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',str(sample/'input_video.mp4')]))['streams'][0]
   self.assertEqual(int(probe['nb_read_frames']),64);self.assertEqual(probe['avg_frame_rate'],'25/1')
   observed=subprocess.check_output(['ffmpeg','-v','error','-i',str(sample/'input_video.mp4'),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
   native=decode_window(path,9,320,180)
   self.assertEqual(observed,encoding_reference_rgb(native))
   self.assertEqual(probe['pix_fmt'],'yuv420p')
   meta=json.loads((sample/'metadata.json').read_text())
   self.assertEqual(hashlib.sha256(observed).hexdigest(),meta['optional']['input_decoded_rgb_sha256'])
   hashes={p.name:sha256(p) for p in sample.iterdir()}
   self.assertEqual(generate_sample(candidate,source,gt,raw,out,commit,'a'*64),sid)
   self.assertEqual(hashes,{p.name:sha256(p) for p in sample.iterdir()})
   (sample/'prompt.txt').write_text('drift')
   with self.assertRaises(FileExistsError):generate_sample(candidate,source,gt,raw,out,commit,'a'*64)

if __name__=='__main__':unittest.main()
