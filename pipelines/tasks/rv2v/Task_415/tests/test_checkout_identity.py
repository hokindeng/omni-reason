from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dulwich import porcelain

from scripts.eventkitchen import _verify_clean_exact_commit


class CheckoutIdentityTests(unittest.TestCase):
    def test_clean_exact_commit_and_dirty_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repository = porcelain.init(root)
            tracked = root / "tracked.txt"
            tracked.write_text("frozen\n", encoding="utf-8")
            porcelain.add(repository, paths=[tracked])
            expected = porcelain.commit(
                repository,
                message=b"fixture",
                author=b"Task415 test <task415@example.invalid>",
                committer=b"Task415 test <task415@example.invalid>",
            ).decode("ascii")
            _verify_clean_exact_commit(root, expected)
            with self.assertRaisesRegex(ValueError, "head differs"):
                _verify_clean_exact_commit(root, "0" * 40)
            (root / "untracked.txt").write_text("dirty\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not clean"):
                _verify_clean_exact_commit(root, expected)


if __name__ == "__main__":
    unittest.main()
