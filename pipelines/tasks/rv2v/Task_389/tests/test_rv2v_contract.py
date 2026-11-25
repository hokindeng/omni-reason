from pathlib import Path
import sys, unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
class RV2VContractTest(unittest.TestCase):
    def test_prompt_has_no_dataset_internal_terms(self):
        for p in Path(ROOT.parent.parent.parent.parent/'validation/task389-rv2v-gate-b').glob('*/prompt.txt'):
            t=p.read_text()
            self.assertNotRegex(t,r'\bAVA\b|official annotation|official track')
    def test_vocabulary_excludes_weak_ids(self):
        sys.path.insert(0,str(ROOT/'scripts'))
        from generate_full import VOCAB
        t=VOCAB
        self.assertIn('37, 61, 74, 77, 79, 80',t)
if __name__=='__main__': unittest.main()
