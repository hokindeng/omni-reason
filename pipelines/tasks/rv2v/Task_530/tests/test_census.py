from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.source import parse_tracks
from src.census import enumerate_windows, branch_problem, marker_is_connected, rejection_from_metrics, summarize, assess_candidate


class CensusTests(unittest.TestCase):
    def enumerate(self, text, available=range(92)):
        t,c=parse_tracks(text)
        return enumerate_windows('01',t,c,set(available))

    def test_one_window_per_parent_not_sliding(self):
        rows, rejected=self.enumerate('1 0 10 0\n2 11 91 1\n3 11 91 1')
        self.assertEqual(len(rows),1)
        self.assertEqual((rows[0]['start'],rows[0]['end']),(3,26))
        self.assertEqual(rejected,[])

    def test_recursive_extension(self):
        rows,_=self.enumerate('1 0 10 0\n2 11 39 1\n3 11 91 1\n4 40 91 2\n5 40 91 2')
        self.assertEqual((rows[0]['start'],rows[0]['end']),(3,47))
        self.assertIn('recursive-lineage',rows[0]['strata'])
        self.assertEqual(len({r['mother'] for r in rows}),len(rows))

    def test_recursion_inside_short_window_is_supported(self):
        rows,_=self.enumerate('1 0 10 0\n2 11 15 1\n3 11 91 1\n4 16 91 2\n5 16 91 2')
        self.assertEqual((rows[0]['start'],rows[0]['end']),(3,26))
        self.assertIn('recursive-lineage',rows[0]['strata'])

    def test_extension_bound(self):
        rows,_=self.enumerate('1 0 10 0\n2 11 60 1\n3 11 91 1\n4 61 91 2\n5 61 91 2')
        self.assertEqual(rows[0]['end'],26)
        self.assertFalse(rows[0]['extended'])

    def test_source_end_window_matches_accepted_boundary_case(self):
        rows,rejected=self.enumerate('1 60 78 0\n2 79 91 1\n3 79 91 1')
        self.assertEqual(rejected,[])
        self.assertEqual((rows[0]['start'],rows[0]['end']),(68,91))

    def test_too_few_postdivision_frames_at_source_end(self):
        rows,rejected=self.enumerate('1 60 85 0\n2 86 91 1\n3 86 91 1')
        self.assertEqual(rows,[])
        self.assertEqual(rejected[0]['reason'],'incomplete_source_or_TRA_window')

    def test_missing_source_rejected(self):
        rows,rejected=self.enumerate('1 0 10 0\n2 11 91 1\n3 11 91 1',set(range(92))-{24})
        self.assertEqual(rows,[])
        self.assertEqual(rejected[0]['reason'],'incomplete_source_or_TRA_window')

    def test_orphan_disappearance_not_repaired(self):
        rows,rejected=self.enumerate('1 0 10 0\n2 11 20 1\n3 11 91 1')
        self.assertEqual(rows,[])
        self.assertEqual(rejected[0]['reason'],'incomplete_or_nonbinary_visible_branch')

    def test_nonadjacent_birth_not_repaired(self):
        rows,rejected=self.enumerate('1 0 10 0\n2 12 91 1\n3 11 91 1')
        self.assertEqual(rows,[])
        self.assertEqual(rejected[0]['reason'],'nonadjacent_daughter_birth')

    def test_quality_thresholds_exact(self):
        base={'visibility_min':60,'first_frame_unrelated_distance':28.01}
        self.assertEqual(rejection_from_metrics(base,23,True),[])
        bad={'visibility_min':59,'first_frame_unrelated_distance':28}
        self.assertEqual(len(rejection_from_metrics(bad,22,False)),4)

    def test_disconnected_and_missing_markers(self):
        labels=np.zeros((12,12),np.uint16)
        labels[2:4,2:4]=1
        self.assertTrue(marker_is_connected(labels,1))
        labels[9,9]=1
        self.assertFalse(marker_is_connected(labels,1))
        self.assertFalse(marker_is_connected(labels,2))

    def test_order_and_split_group(self):
        rows,_=self.enumerate('1 0 10 0\n2 11 39 1\n3 11 91 1\n4 40 91 2\n5 40 91 2')
        self.assertEqual([r['mother'] for r in rows],[1,2])
        self.assertEqual({r['source_split_group'] for r in rows},{'Fluo-N2DL-HeLa/01'})

    def test_accounting(self):
        rows=[{'accepted':True,'reasons':[],'sequence':'01','start':3,'end':26,'strata':['single-division']},
              {'accepted':False,'reasons':['a','b'],'sequence':'01','start':3,'end':26,'strata':[]}]
        summary=summarize(rows,[{'reason':'semantic'}])
        self.assertEqual(summary['annotated_parents'],3)
        self.assertEqual(summary['pixel_QC_pass'],1)
        self.assertEqual(summary['source_frame_pairs_in_passing_queries'],24)

    def test_one_output_when_extension_fails_but_base_passes(self):
        tracks,children=parse_tracks('1 0 10 0\n2 11 39 1\n3 11 91 1\n4 40 91 2\n5 40 91 2')
        candidate=enumerate_windows('01',tracks,children,set(range(92)))[0][0]
        seq=SimpleNamespace(seq='01',tracks=tracks,children=children)
        with patch('src.census.assess_window',side_effect=[
                {'accepted':False,'reasons':['low_lineage_visibility']},
                {'accepted':True,'reasons':[]}]) as check:
            result=assess_candidate(seq,candidate,{})
        self.assertTrue(result['accepted'])
        self.assertEqual(check.call_args_list[1].args[1]['end'],26)
        self.assertEqual(result['rejected_extension']['end'],47)

    def test_no_fallback_for_accepted_extension(self):
        candidate={'extended':True}
        with patch('src.census.assess_window',return_value={'accepted':True}) as check:
            self.assertTrue(assess_candidate(None,candidate,{})['accepted'])
        self.assertEqual(check.call_count,1)


if __name__=='__main__':unittest.main()
