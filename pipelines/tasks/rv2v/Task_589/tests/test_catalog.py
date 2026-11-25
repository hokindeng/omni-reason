import unittest,tempfile,json,hashlib
from pathlib import Path
from core.catalog import load_catalog,selected_rows
class CatalogTests(unittest.TestCase):
 def test_first_n_keeps_global_ids_and_validation_order(self):
  rows=[{'ordinal':i}for i in range(8)];selection=[6,1,4]
  self.assertEqual(selected_rows(rows,selection,num_samples=2),[rows[6],rows[1]])
  self.assertEqual(selected_rows(rows,selection,True,2),rows[:2])
  with self.assertRaises(ValueError):selected_rows(rows,selection,num_samples=4)
 def test_frozen_source_tampering_fails_before_catalog_use(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d);raw=b'[]';(p/'candidates.json').write_bytes(raw)
   (p/'freeze.json').write_text(json.dumps({'schema':'task589-source-freeze/1','files':{'candidates.json':hashlib.sha256(raw).hexdigest()}}))
   (p/'candidates.json').write_bytes(b'[1]')
   with self.assertRaisesRegex(ValueError,'identity drift'):load_catalog(p)
if __name__=='__main__':unittest.main()
