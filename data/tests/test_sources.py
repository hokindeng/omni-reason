"""Attribution remains complete and independent of access approval."""
import importlib.util
from pathlib import Path
import json
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('sources',ROOT/'sources.py')
sources=importlib.util.module_from_spec(spec);spec.loader.exec_module(sources)


class SourceTests(unittest.TestCase):
    def test_complete_roster_and_scope_markers(self):
        c=sources.load()
        self.assertEqual((len(c['sources']),len(c['task_sources'])),(326,340))
        self.assertEqual(sum(v['scope_limited_or_mixed'] for v in c['sources'].values()),86)
        self.assertTrue(all('access_decision' not in v for v in c['sources'].values()))
        for language in ['en','zh']:
            text=sources.render(language)
            for task in c['task_sources']:
                self.assertIn('id="'+sources.anchor(task)+'"',text)

    def test_unknown_source_is_not_silently_dropped(self):
        c=sources.load();c['task_sources']['tv2v:Task_119']=['UNKNOWN']
        original=Path.read_text
        def read(path,*args,**kwargs):
            return json.dumps(c) if path==ROOT/'sources.json' else original(path,*args,**kwargs)
        with patch.object(Path,'read_text',read),self.assertRaisesRegex(ValueError,'Unknown'):
            sources.load()


if __name__=='__main__':unittest.main()
