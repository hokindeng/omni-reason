import unittest,tempfile,json,hashlib,shutil
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.catalog import load_catalog,selected_rows
class CatalogTest(unittest.TestCase):
 def test_scope_selection_and_first_n(self):
  f,i,r,s=load_catalog(Path(__file__).resolve().parents[1]/'config')
  self.assertEqual(len(r),4149);self.assertEqual(len(s),8)
  self.assertEqual({r[n]['split']for n in s},{'train','test'})
  self.assertEqual(selected_rows(r,s,True,3),r[:3]);self.assertEqual(selected_rows(r,s,False,3),[r[n]for n in s[:3]])
 def test_tamper_fails_before_reading_raw(self):
  with tempfile.TemporaryDirectory()as d:
   target=Path(d)/'config';shutil.copytree(Path(__file__).resolve().parents[1]/'config',target)
   (target/'candidates.json').write_text('[]')
   with self.assertRaisesRegex(ValueError,'identity drift'):load_catalog(target)
