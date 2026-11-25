import unittest
import numpy as np
from pipeline.camera_motion import fixed_camera_motion


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[960., 0., 480.], [0., 960., 270.], [0., 0., 1.]])
        self.e = np.eye(4)
        self.xyz = np.zeros((11, 2, 3))
        self.xyz[:, :, 2] = 10
        self.xyz[:, 1, 0] = np.linspace(0, 1, 11)

    def test_static_background_and_known_actor_motion(self):
        r = fixed_camera_motion(self.xyz, self.k, self.e)
        np.testing.assert_array_equal(r['accepted'], [False, True])
        np.testing.assert_allclose(r['motion_p90_pixels'], [0, 57.6])

    def test_camera_pan_does_not_turn_static_world_into_motion(self):
        world = self.xyz[:, :1].copy()
        camera_x = world[:, 0, 0] - np.linspace(0, 2, 11)
        actual_screen_x = 960 * camera_x / 10 + 480
        self.assertGreater(np.ptp(actual_screen_x), 100)
        r = fixed_camera_motion(world, self.k, self.e)
        self.assertEqual(r['motion_p90_pixels'][0], 0)
        self.assertFalse(r['accepted'][0])

    def test_behind_camera_crossing_and_nonfinite_rejected(self):
        for bad_depth in (-1, 0, 1e-9, np.nan):
            with self.subTest(depth=bad_depth):
                xyz = self.xyz.copy()
                xyz[5, 1, 2] = bad_depth
                r = fixed_camera_motion(xyz, self.k, self.e)
                self.assertFalse(r['accepted'][1])
                self.assertEqual(r['reason'][1], 'invalid_fixed_camera_projection')

    def test_world_origin_translation_keeps_result(self):
        e = self.e.copy()
        e[:3, 3] = [-2, 3, -4]
        translated = self.xyz + [2, -3, 4]
        r = fixed_camera_motion(translated, self.k, e)
        np.testing.assert_allclose(r['motion_p90_pixels'], [0, 57.6])

    def test_bad_calibration_and_shape_rejected(self):
        with self.assertRaises(ValueError):
            fixed_camera_motion(self.xyz[0], self.k, self.e)
        bad = self.e.copy()
        bad[0, 0] = 2
        with self.assertRaises(ValueError):
            fixed_camera_motion(self.xyz, self.k, bad)

    def test_source_rotation_quantization_tolerated_without_rewriting(self):
        e = np.array([[-.90576171875,0,.423583984375,-.3028971552848816],
                      [-.12115478515625,-.95849609375,-.259033203125,.3678385615348816],
                      [.406005859375,-.285888671875,.8681640625,3.2161459922790527],
                      [0,0,0,1.]])
        original=e.copy()
        r=fixed_camera_motion(self.xyz,self.k,e)
        self.assertFalse(r['accepted'][0])
        self.assertTrue(r['accepted'][1])
        np.testing.assert_array_equal(e,original)


if __name__ == '__main__':
    unittest.main(verbosity=2)
