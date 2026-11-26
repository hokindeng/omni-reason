"""Check agreement across task identities, experiment views and generated docs."""
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]

def read(name):
    return json.loads((ROOT/name).read_text())

class Consistency(unittest.TestCase):
    def test_task_roster_and_fields_agree(self):
        catalog = read('data/task-catalog.json')
        semantics = [json.loads(x) for x in (ROOT/'data/tasks.jsonl').read_text().splitlines()]
        registry = read('pipelines/tasks/registry.json')['rows']
        maps = [{r['task_key']:r for r in rows} for rows in [catalog, semantics, registry]]
        self.assertTrue(all(len(rows)==len(mapping)==340 for rows,mapping in zip([catalog,semantics,registry],maps)))
        self.assertEqual(set(maps[0]),set(maps[1]))
        self.assertEqual(set(maps[0]),set(maps[2]))
        splits = read('benchmark/task-splits.json')
        main, transfer = set(splits['main170']),set(splits['additional170'])
        self.assertEqual((len(main),len(transfer),len(main&transfer)),(170,170,0))
        self.assertEqual(main|transfer,set(maps[0]))
        for row in catalog:
            key=row['task_key'];semantic=maps[1][key];source=maps[2][key]
            self.assertEqual(row['source_directories'],[source['directory']])
            self.assertEqual(row['split'],'Main' if key in main else 'Transfer')
            self.assertEqual(bool(semantic['in_bench170']),key in main)
            self.assertEqual(row['modality'],key.split(':')[0])
            self.assertTrue((ROOT/source['directory']/'README.md').is_file())
        self.assertEqual({r['task_key'] for r in read('benchmark/indexes/mini.json')['items']},main)
        self.assertEqual(sum(r['final_samples'] for r in catalog),30_655_520)

    def test_every_experiment_resolves_to_a_published_group(self):
        groups={r['group']:r for r in read('experiments/inference/indexes/catalog.json')['groups']}
        index=read('experiments/setup/index.json')
        self.assertEqual(len(index['runs']),54)
        for run in index['runs']:
            self.assertIn(run['inference_group'],groups)
            self.assertNotIn('media_status',run)
        for name in ['omni-reason-1','ltx-2.3-base']:
            self.assertEqual(groups['full/main/'+name]['samples'],850)
            self.assertEqual(groups['full/transfer/'+name]['samples'],827)
            self.assertEqual(groups['mini/'+name]['samples'],141)
        self.assertNotIn('paper_pages',index)

    def test_generated_views_match_their_sources(self):
        spec=importlib.util.spec_from_file_location('render_docs',ROOT/'tools/release/render_docs.py')
        renderer=importlib.util.module_from_spec(spec);spec.loader.exec_module(renderer)
        for path,text in renderer.generated().items():
            with self.subTest(path=path.relative_to(ROOT)):
                self.assertEqual(path.read_text(),text)

if __name__=='__main__':
    unittest.main()
