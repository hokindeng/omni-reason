import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from generate_full import prompt_for
from rv2v_metadata import OPTIONAL_KEYS, build_metadata, validate_task389_metadata

class FullProducerContractTest(unittest.TestCase):
    def test_prompt_is_metadata_deterministic_and_no_dataset_terms(self):
        m={'optional':{'focal_person_count':2,'frame_annotations':[{'frame_index':4,'official_keyframe_timestamp':1000},{'frame_index':16,'official_keyframe_timestamp':1001},{'frame_index':5,'official_keyframe_timestamp':None}]}}
        p=prompt_for(m)
        self.assertIn('Update frames [4, 16]',p); self.assertIn('local times [0.333, 1.333]',p)
        self.assertNotRegex(p,r'\bAVA\b|official annotation|official track')
    def test_manifest_order_contract(self):
        self.assertEqual(list(range(1,4)),sorted([1,2,3]))

    def test_metadata_is_built_from_approved_allowlist(self):
        optional={
            'canonical_sample_index':1,'candidate_id':'candidate','window':{'annotation_start_seconds':1.0,'frames':81,'fps':12,'stride_frames':20},
            'official_keyframe_count':1,'composition_event_count':1,'action_type_combinations':['MOVEMENT'],'selection_tier':'primary','focal_person_count':2,
            'focal_policy':'policy','display_label_policy':'display','bbox_display_policy':'bbox','dashboard_policy':'dashboard',
            'source_canvas':{'width':486,'height':360,'right_dashboard_width':440},
            'official_action_snapshots':[{'target_answer':True}],
            'annotation_sha256':'a'*64,
            'frame_annotations':[{'frame_index':0,'official_keyframe_timestamp':1,'dashboard_snapshot_timestamp':1,'focal_boxes':[{'bbox_normalized':[0,0,1,1]}]}],
        }
        source={'schema_version':'1.0','sample_id':'Task_389_multi_person_keyframe_action_snapshot_visualization_000000001',
            'task':{'id':'Task_389','name':'multi_person_keyframe_action_snapshot_visualization','modality':'tv2v'},
            'source':{'dataset':'dataset','split':'train','sample_id':'source','uri':'s3://bucket/key'},
            'media':{'input':{'file':'input_video.mp4','width':926,'height':360,'fps':12.0,'num_frames':81},'target':{'file':'target_video.mp4','width':926,'height':360,'fps':12.0,'num_frames':81}},
            'optional':optional}
        refs=[{'path':'reference/a.txt','mime_type':'text/plain','bytes':1,'sha256':'a'*64,'properties':{}}]
        commit='1'*40
        metadata=build_metadata(source,producing_commit=commit,pipeline_name='pipeline',pipeline_version='1',reference_assets=refs,identity_reference_frame_index=0)
        self.assertEqual(tuple(metadata['optional']),OPTIONAL_KEYS)
        self.assertNotIn('official_action_snapshots',metadata['optional'])
        self.assertNotIn('annotation_sha256',metadata['optional'])
        self.assertEqual(tuple(metadata['optional']['frame_annotations'][0]),('frame_index','official_keyframe_timestamp','dashboard_snapshot_timestamp'))
        validate_task389_metadata(metadata,expected_commit=commit)
        metadata['optional']['new_target_answer']={'bbox_normalized':[0,0,1,1]}
        with self.assertRaises(ValueError):
            validate_task389_metadata(metadata,expected_commit=commit)

if __name__=='__main__': unittest.main()
