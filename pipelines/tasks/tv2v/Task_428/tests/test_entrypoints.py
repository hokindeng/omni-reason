import ast
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import core.base

class EntrypointTests(unittest.TestCase):
    def test_all_scripts_parse(self):
        for path in (ROOT/'scripts').glob('*.py'):
            with self.subTest(path=path.name):ast.parse(path.read_text())
    def test_generator_imports_real_metadata_helpers(self):
        tree=ast.parse((ROOT/'scripts/generate.py').read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.module=='core.base':
                for item in node.names:self.assertTrue(hasattr(core.base,item.name),item.name)
