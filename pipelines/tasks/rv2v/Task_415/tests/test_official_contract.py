from __future__ import annotations

import unittest

from src.pipeline.official_contract import (
    DEFECT_INTERVALS,
    DEPTH_ROSTER,
    TEST_SESSIONS,
    TOOLKIT_COMMIT,
    TOOLKIT_FILE_SHA256,
    TRAIN_SESSIONS,
    archive_activity_for_toolkit,
    assert_window_is_not_defective,
    defect_intervals_us,
    official_split,
    toolkit_activity_for_archive,
    validate_depth_roster_member,
)
from src.pipeline.source_inventory import ARCHIVES, required_member_names


class OfficialContractTests(unittest.TestCase):
    def test_archive_and_publisher_split_identity(self):
        self.assertEqual(len(ARCHIVES), 14)
        self.assertEqual(len({item.file_uuid for item in ARCHIVES}), 14)
        self.assertEqual({item.session for item in ARCHIVES}, TRAIN_SESSIONS | TEST_SESSIONS)
        for archive in ARCHIVES:
            self.assertEqual(archive.split, official_split(archive.session))
            self.assertGreater(archive.bytes, 20_000_000_000)
            self.assertEqual(len(archive.publisher_md5), 32)

    def test_depth_roster_and_member_names_are_frozen(self):
        self.assertEqual(sum(map(len, DEPTH_ROSTER.values())), 32)
        validate_depth_roster_member("Session_09", "sandwich")
        with self.assertRaises(ValueError):
            validate_depth_roster_member("Session_09", "cut_bread")
        names = required_member_names("Session_09", "sandwich")
        self.assertEqual(len(names), 5)
        self.assertEqual(len(set(names)), 5)

    def test_session03_toolkit_label_is_bound_to_exact_raw_member_root(self):
        self.assertEqual(archive_activity_for_toolkit("Session_03", "tea_2"), "tea_1")
        self.assertEqual(toolkit_activity_for_archive("Session_03", "tea_1"), "tea_2")
        self.assertEqual(archive_activity_for_toolkit("Session_06", "tea_1"), "tea_1")
        self.assertTrue(
            all(
                name.startswith("Session_03/tea_1/dataset/")
                for name in required_member_names("Session_03", "tea_2")
            )
        )
        with self.assertRaises(ValueError):
            validate_depth_roster_member("Session_03", "tea_1")

    def test_defect_intervals_and_toolkit_digests_are_exact(self):
        self.assertEqual(len(DEFECT_INTERVALS), 12)
        self.assertEqual(len(TOOLKIT_COMMIT), 40)
        self.assertEqual(len(TOOLKIT_FILE_SHA256), 5)
        self.assertTrue(all(len(value) == 64 for value in TOOLKIT_FILE_SHA256.values()))
        cut_bread = defect_intervals_us("Session_09", "cut_bread")
        self.assertEqual(len(cut_bread), 1)
        start, end = cut_bread[0]
        with self.assertRaisesRegex(ValueError, "defect"):
            assert_window_is_not_defective(
                "Session_09", "cut_bread", first_target_us=start, last_target_us=end
            )
        assert_window_is_not_defective(
            "Session_09", "cut_bread", first_target_us=end + 1_000_000, last_target_us=end + 2_000_000
        )


if __name__ == "__main__":
    unittest.main()
