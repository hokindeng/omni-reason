import io,json,tempfile,unittest,sys
from pathlib import Path
import numpy as np
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.pipeline import candidates,build,validate,sha,decode_source,encode,TASK_ID,TASK_NAME
from core.writer import publish,output_lock

class PipelineTests(unittest.TestCase):
    def test_pairs_first_n_and_global_identity(self):
        a={'cameras':[{}]*5,'first_unit_index':1};b={'cameras':[{}]*3,'first_unit_index':21}
        all_units=list(candidates([a,b]))
        self.assertEqual(len(all_units),26)
        self.assertEqual({(i,j) for _,_,i,j in all_units[:20]}, {(i,j) for i in range(5) for j in range(5) if i!=j})
        self.assertEqual(list(candidates([a,b],limit=22)),all_units[:22])
        self.assertEqual([v[0] for v in candidates([a,b],[20,1,26])],[1,20,26])
        with self.assertRaises(ValueError):list(candidates([a],indices=[21]))
        with self.assertRaises(ValueError):list(candidates([a],limit=0))

    def test_full_trajectory_reference_rgb_and_strict_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);raw=p/'source.hdf5';commit='a'*40
            frames=[np.full((32,32,3),(40+k*5,80,180),dtype=np.uint8) for k in range(7)]
            encode(p/'cam.mp4',frames)
            with h5py.File(raw,'w') as h:
                env=h.create_group('env');env.attrs['n_cams']=2
                env.create_dataset('state',data=np.zeros((7,5)))
                for i,fmt in [(0,'RGB'),(1,'BGR')]:
                    d=env.create_group(f'cam{i}_video').create_dataset('frames',data=np.frombuffer((p/'cam.mp4').read_bytes(),dtype=np.uint8))
                    d.attrs['image_format']=fmt;d.attrs['T']=7
            e={'member':'hdf5/source.hdf5','raw':{'sha256':sha(raw),'bytes':raw.stat().st_size,'uri':'s3://example/source.hdf5','version_id':'immutable'},'robot':'synthetic','camera_configuration':'test','cameras':[{'image_format':fmt,'T':7,'width':32,'height':32} for fmt in ('RGB','BGR')]}
            decoded,times=decode_source(raw,e,0,1)
            self.assertTrue(np.array_equal(decoded[0][0][:,:,::-1],decoded[1][0]))
            # Upstream metadata_helper assigns cam0 format to undeclared cameras.
            with h5py.File(raw,'r+') as h:del h['env/cam1_video/frames'].attrs['image_format']
            e['cameras'][1]['image_format']='RGB';e['raw'].update(sha256=sha(raw),bytes=raw.stat().st_size)
            inherited,_=decode_source(raw,e,0,1)
            self.assertTrue(np.array_equal(inherited[0][0],inherited[1][0]))
            with h5py.File(raw,'r+') as h:h['env/cam1_video/frames'].attrs['image_format']='BGR'
            e['cameras'][1]['image_format']='BGR';e['raw'].update(sha256=sha(raw),bytes=raw.stat().st_size)
            out=p/'samples';sid=f'{TASK_ID}_{TASK_NAME}_000000001'
            builder=lambda d:build(d,raw,1,e,0,1,commit)
            validator=lambda d:validate(d,commit,(sid,e['member'],0,1))
            with output_lock(out):
                self.assertEqual(publish(out,sid,builder,validator),'created')
                before={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}
                self.assertEqual(publish(out,sid,builder,validator,True),'verified-existing')
                with self.assertRaises(FileExistsError):publish(out,sid,builder,validator)
                self.assertEqual(before,{str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()})
                m=json.loads((out/sid/'metadata.json').read_text())
                self.assertEqual(m['media']['target']['num_frames'],7)
                self.assertEqual(m['optional']['evaluation_target_frame_range'],[1,7])
                (out/sid/'prompt.txt').write_text('drift')
                with self.assertRaises(ValueError):publish(out,sid,builder,validator,True)
                self.assertEqual((out/sid/'prompt.txt').read_text(),'drift')
            with h5py.File(raw,'r+') as h:h['env/cam1_video/frames'].attrs['T']=6
            e['raw'].update(sha256=sha(raw),bytes=raw.stat().st_size)
            with self.assertRaises(ValueError):decode_source(raw,e,0,1)

    def test_failed_generation_not_canonical(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'samples'
            with output_lock(out):
                def broken(d):
                    (d/'partial').write_text('partial');raise RuntimeError('failure')
                with self.assertRaises(RuntimeError):publish(out,'sample',broken,lambda d:None)
                self.assertEqual(list(out.iterdir()),[])

if __name__=='__main__':unittest.main()
