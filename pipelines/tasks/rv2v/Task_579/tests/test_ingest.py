from pathlib import Path
import sys
import tempfile
import time
import unittest
import zlib

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.ingest import Budget,fetch_member,fetch_range


class IngestTests(unittest.TestCase):
    def test_cached_crc_rejects_corruption_without_fetch(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'sample.mp4';path.write_bytes(b'altered')
            item={'member':{'name':'sample.mp4','size':7,'compressed_size':7,'directory':False,'crc32':f'{zlib.crc32(b"correct"):08x}'}}
            with self.assertRaisesRegex(ValueError,'CRC'):
                fetch_member(item,path,Budget(time.time()+60,10))

    def test_directory_traversal_rejected_before_io(self):
        item={'member':{'name':'../outside','size':1,'compressed_size':1,'directory':False}}
        with self.assertRaisesRegex(ValueError,'Unsafe'):
            fetch_member(item,Path('/unwritten'),Budget(time.time()+60,10))

    def test_deadline_and_byte_budget_fail_before_request(self):
        with self.assertRaisesRegex(ValueError,'Deadline'):
            Budget(time.time()-1,100).check(1)
        with self.assertRaisesRegex(ValueError,'byte budget'):
            Budget(time.time()+60,100).check(101)


if __name__=='__main__':unittest.main()
