import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.pipeline.selection import build_selection
from src.pipeline.config import SUBSETS,TASK_ID,TASK_NAME
from core.sample import verify_existing
from core.commit_archive import git_object, tree_hash, verify_archive
from src.pipeline.geometry import native_size
from src.pipeline.source import iter_sources
class ContractTests(unittest.TestCase):
    def test_explicit_manifest_paths_with_repeated_task_directory(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);subset=root/SUBSETS[0];task='libero_object_task0'
            base=subset/'libero_object'/task
            h=base/'replayed_demos'/'demo.hdf5';h.parent.mkdir(parents=True);h.touch()
            videos=[]
            for view in ('agentview','eye_in_hand'):
                v=base/'video_datasets'/task/'videos'/f'demo_0_{view}_rgb.mp4'
                v.parent.mkdir(parents=True,exist_ok=True);v.touch()
                videos.append('outputs/object_rigid/'+v.relative_to(subset).as_posix())
            row={'aligned_demo':'demo_0','task_id':0,'task_suite':'libero_object','aligned_hdf5':'outputs/object_rigid/'+h.relative_to(subset).as_posix(),
                 'demo_id':1,'language':'test','num_samples':100,'video_files':list(videos)}
            manifest=subset/'manifest.jsonl';manifest.write_text(json.dumps(row)+'\n')
            self.assertEqual(next(iter_sources(root)).manifest_num_samples,100)
            row['video_files'][0]=row['video_files'][0].replace('/videos/','/wrong/')
            manifest.write_text(json.dumps(row)+'\n')
            with self.assertRaises(ValueError):next(iter_sources(root))
            row.pop('video_files');row['single_videos']=['/publisher/root/'+v for v in videos]
            manifest.write_text(json.dumps(row)+'\n')
            self.assertEqual(next(iter_sources(root)).pairing_basis,'explicit-camera-list')
            row['single_videos']=[];manifest.write_text(json.dumps(row)+'\n')
            self.assertEqual(next(iter_sources(root)).pairing_basis,'documented-layout')
    def test_native_publisher_geometry(self):
        for subset in SUBSETS:
            self.assertEqual(native_size(subset,'eye_in_hand_rgb'),(512,512))
            edge=1024 if subset.endswith('-soft') else 512
            self.assertEqual(native_size(subset,'agentview_rgb'),(edge,edge))
        with self.assertRaises(ValueError): native_size('unknown','agentview_rgb')
    def census(self):
        rows=[]
        summary={}
        for subset in SUBSETS:
            keys=[]
            for side,n in (("min",81),("max",200)):
                key=f"{subset}/{side}";keys.append(key)
                rows.append({"episode_key":key,"subset":subset,"num_frames":n,
                    "hdf5":{"path":"source.h5","sha256":"a"*64},"hdf5_member":"data/demo_0",
                    "hdf5_member_sha256":"b"*64,
                    "streams":{view:{"path":view+".mp4","sha256":"c"*64,"frames":n}
                               for view in ("agentview_rgb","eye_in_hand_rgb")}})
            summary[subset]={"length_min_episodes":[keys[0]],"length_max_episodes":[keys[1]]}
        return {"status":"PASS","episode_count":4000,"census_digest":"d"*64,
                "episodes":rows,"subset_summary":summary}
    def test_selection_boundaries(self):
        a=build_selection(self.census())
        self.assertEqual(a["sample_count"],8)
        self.assertEqual({s["start_frame"] for s in a["samples"]},{0,119})
        self.assertTrue(all(len(s["frame_indices"])==81 for s in a["samples"]))
        self.assertEqual(a,build_selection(self.census()))
        self.assertTrue(all(s["sample_id"].startswith(TASK_ID+"_"+TASK_NAME+"_") for s in a["samples"]))
    def test_failed_census_rejected(self):
        c=self.census();c["status"]="FAIL"
        with self.assertRaises(ValueError):build_selection(c)
    def test_missing_camera_list_gets_formal_sample(self):
        import copy
        c=self.census();r=copy.deepcopy(c['episodes'][0]);r['episode_key']='object-rigid/layout-edge'
        r['pairing_basis']='documented-layout';c['episodes'].append(r)
        s=build_selection(c);self.assertEqual(s['sample_count'],9)
        self.assertTrue(any('manifest:empty-camera-list' in x['strata'] for x in s['samples']))
    def test_partial_collision_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertFalse(verify_existing(Path(t),{}))
    def test_no_state_or_dual_panel_in_contract(self):
        c=json.loads((ROOT/"design/contract-v1.json").read_text())
        self.assertFalse(c["hidden_state_model_input"])
        self.assertFalse(c["resize_crop_overlay"])
        self.assertEqual(c["score_frame_offsets"],[1,80])
    def test_archive_identity_and_extra_file_refusal(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/"code";root.mkdir()
            (root/"a").write_bytes(b"hello")
            tree=tree_hash(root).hex()
            payload=f"tree {tree}\nauthor Test <test@example.com> 0 +0000\ncommitter Test <test@example.com> 0 +0000\n\ntest\n".encode()
            proof=Path(t)/"commit";proof.write_bytes(payload)
            commit=git_object("commit",payload).hex()
            self.assertTrue(verify_archive(root,commit,proof)["clean_exact_archive"])
            (root/"extra").write_bytes(b"x")
            with self.assertRaises(ValueError):verify_archive(root,commit,proof)
if __name__=="__main__":unittest.main()
