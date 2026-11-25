import unittest
from window_policy import reset_inside_window

class WindowPolicyTests(unittest.TestCase):
    def test_preroll_reset_does_not_reject_later_contiguous_window(self):
        self.assertFalse(reset_inside_window(22,81,True))
    def test_initial_episode_observation_can_start_clip(self):
        self.assertFalse(reset_inside_window(81,81,True))
    def test_reset_in_first_transition_is_rejected(self):
        self.assertTrue(reset_inside_window(82,81,True))
    def test_reset_in_last_transition_is_rejected(self):
        self.assertTrue(reset_inside_window(161,81,True))
    def test_reset_after_clip_does_not_reject_clip(self):
        self.assertFalse(reset_inside_window(162,81,True))
    def test_no_reset(self):
        self.assertFalse(reset_inside_window(120,81,False))
    def test_invalid_indices(self):
        with self.assertRaises(ValueError):reset_inside_window(-1,0,True)
